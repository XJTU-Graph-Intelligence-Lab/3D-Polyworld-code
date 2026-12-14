import torch
import torch.nn as nn

from models.roof_anchored_topology_reasoner import (
    RoofAnchoredTopologyReasoner,
    log_optimal_transport,
    new_sort_sync_nms_graph,
    scores_to_permutations,
)


class EdgeScoreHead(nn.Module):
    def __init__(self, edge_channels, hidden_channels=None):
        super().__init__()
        hidden_channels = edge_channels if hidden_channels is None else hidden_channels
        self.net = nn.Sequential(
            nn.LayerNorm(edge_channels),
            nn.Linear(edge_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, edge_attr):
        return self.net(edge_attr).squeeze(-1)


class EdgeAugmentedRoofTopologyReasoner(RoofAnchoredTopologyReasoner):
    """Roof prior adapter that uses edge-aux GNN edge states for roof scores."""

    def load_prefixed_checkpoint(self, model_path, device):
        self._edge_aux_pretrained_model_path = model_path
        super().load_prefixed_checkpoint(model_path, device)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        gnn_cfg = kwargs.get("gnn_cfg", None)
        if gnn_cfg is None and len(args) >= 3:
            gnn_cfg = args[2]

        edge_channels = self.score_clock.conv1.in_channels // 2
        if gnn_cfg is not None and hasattr(gnn_cfg, "graph_transformer_params"):
            edge_channels = int(gnn_cfg.graph_transformer_params.hidden_channels)

        edge_score_cfg = getattr(gnn_cfg, "edge_score", None) if gnn_cfg is not None else None
        edge_hidden = (
            getattr(edge_score_cfg, "hidden_channels", edge_channels)
            if edge_score_cfg is not None
            else edge_channels
        )
        self.edge_score_scale = (
            float(getattr(edge_score_cfg, "scale", 0.1))
            if edge_score_cfg is not None
            else 0.1
        )
        self.edge_score_head = EdgeScoreHead(edge_channels, edge_hidden)
        self._load_edge_score_head_if_available()

    def _load_edge_score_head_if_available(self):
        model_path = getattr(self, "_edge_aux_pretrained_model_path", None)
        if model_path is None:
            return

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        translated = {}
        own_state = self.state_dict()
        for key, value in state_dict.items():
            if key.startswith("edge_score_head.") and key in own_state:
                if own_state[key].shape == value.shape:
                    translated[key] = value
        if translated:
            self.load_state_dict(translated, strict=False)
        print(
            f"[EdgeAugmentedRoofTopologyReasoner] loaded {len(translated)} edge score keys "
            f"from {model_path}"
        )

    def _run_gnn_with_edges(self, desc, norm_graph, features, valid_mask):
        if hasattr(self.gnn, "forward_with_edges"):
            out, edge_attr, edge_index = self.gnn.forward_with_edges(
                desc, norm_graph, features, valid_mask
            )
            return out, None, edge_attr, edge_index

        if self.gnn_type in {
            "geometry_aware_graph_transformer",
            "edge_augmented_geometry_aware_graph_transformer",
            "edge_augmented_geometry_aware_graph_transformer",
        }:
            out, offset = self.gnn(desc, norm_graph, features, valid_mask)
        else:
            out, offset = self.gnn(desc, norm_graph)
        return out, offset, None, None

    def _edge_scores_to_dense(self, edge_attr, edge_index, batch_size, num_nodes, device, dtype,
                              edge_logits=None):
        dense_scores = torch.zeros(batch_size, num_nodes, num_nodes, device=device, dtype=dtype)
        if edge_attr is None or edge_index is None or edge_attr.numel() == 0:
            return dense_scores

        if edge_logits is None:
            edge_logits = self.edge_score_head(edge_attr)
        edge_logits = edge_logits.to(dtype=dtype)
        src = edge_index[0].to(device)
        dst = edge_index[1].to(device)
        batch_idx = torch.div(src, num_nodes, rounding_mode="floor")
        src_local = src % num_nodes
        dst_local = dst % num_nodes
        valid = (
            (batch_idx >= 0)
            & (batch_idx < batch_size)
            & (torch.div(dst, num_nodes, rounding_mode="floor") == batch_idx)
            & (src_local >= 0)
            & (src_local < num_nodes)
            & (dst_local >= 0)
            & (dst_local < num_nodes)
        )
        if valid.any():
            dense_scores.index_put_(
                (batch_idx[valid], src_local[valid], dst_local[valid]),
                edge_logits[valid],
                accumulate=False,
            )
        return dense_scores

    def _add_edge_scores(self, scores, edge_attr, edge_index, edge_logits=None):
        if self.edge_score_scale == 0:
            return scores
        batch_size, num_nodes, _ = scores.shape
        edge_scores = self._edge_scores_to_dense(
            edge_attr,
            edge_index,
            batch_size,
            num_nodes,
            scores.device,
            scores.dtype,
            edge_logits=edge_logits,
        )
        return scores + self.edge_score_scale * edge_scores

    def _score_roof_graph(self, desc1, norm_graph, features, valid_mask):
        desc, offset, edge_attr, edge_index = self._run_gnn_with_edges(
            desc1, norm_graph, features, valid_mask
        )
        if offset is not None:
            norm_graph = norm_graph + offset * self.correction_radius

        scores_1 = self.score_clock(desc)
        scores_2 = self.score_count(desc)
        scores = scores_1 + torch.transpose(scores_2, 1, 2)
        edge_aux = None
        if edge_attr is not None and edge_index is not None:
            edge_aux = {
                "edge_logits": self.edge_score_head(edge_attr),
                "edge_index": edge_index,
            }
        scores = self._add_edge_scores(
            scores, edge_attr, edge_index,
            edge_logits=None if edge_aux is None else edge_aux["edge_logits"],
        )

        mask_row = valid_mask.unsqueeze(-1)
        mask_col = valid_mask.unsqueeze(1)
        pair_mask = mask_row & mask_col
        scores = scores * pair_mask

        if not torch.isfinite(scores).all():
            scores = torch.where(
                torch.isfinite(scores),
                scores,
                torch.full_like(scores, -1e6),
            )

        sinkhorn_log_prob = log_optimal_transport(
            scores, self.sinkhorn_iterations, scores.device
        )
        if not torch.isfinite(sinkhorn_log_prob).all():
            sinkhorn_log_prob = torch.where(
                torch.isfinite(sinkhorn_log_prob),
                sinkhorn_log_prob,
                torch.full_like(sinkhorn_log_prob, -1e6),
            )

        permutation = scores_to_permutations(scores)
        return scores, sinkhorn_log_prob, pair_mask, permutation, edge_aux

    def forward(self, image, gt_vertices, gt_index, sorted_thr, nms_num):
        # The detector loss must reach the coordinate backbone. Only discrete
        # candidate selection is detached from autograd.
        _, det_outputs = self.coord_backbone(image)
        det_logits = self._extract_detection_logits(det_outputs)
        with torch.no_grad():
            _, roof_graph, _, _ = self.suppression(det_logits.detach())

        if gt_vertices is not None and gt_index is not None:
            roof_graph, roof_valid_mask = new_sort_sync_nms_graph(
                roof_graph,
                gt_vertices,
                gt_index,
                thr=sorted_thr,
                device=image.device,
                nms_num=nms_num,
            )
        else:
            roof_valid_mask = torch.ones(
                roof_graph.shape[:2], dtype=torch.bool, device=roof_graph.device
            )

        features, _ = self.feature_backbone(image)
        width = image.shape[-1]
        norm_graph = self.normalize_coordinates(roof_graph, width, "global")
        desc1 = self.get_graph_feature(roof_graph, features)
        desc1 = desc1 * roof_valid_mask.unsqueeze(1).float()
        scores, sinkhorn_log_prob, pair_mask, permutation, edge_aux = self._score_roof_graph(
            desc1, norm_graph, features, roof_valid_mask
        )
        return {
            "det_logits": det_logits,
            "det_outputs": det_outputs,
            "graph": roof_graph,
            "valid_mask": roof_valid_mask,
            "features": features,
            "desc": desc1,
            "scores": scores,
            "sinkhorn_log_prob": sinkhorn_log_prob,
            "pair_mask": pair_mask,
            "permutation": permutation,
            "edge_aux": edge_aux,
        }

    @torch.no_grad()
    def predict(self, image, gt_vertices=None, gt_index=None, sorted_thr=None, nms_num=None):
        _, det_outputs = self.coord_backbone(image)
        det_logits = self._extract_detection_logits(det_outputs)
        _, roof_graph, _, paddings = self.suppression(det_logits)

        features, _ = self.feature_backbone(image)
        width = image.shape[-1]
        norm_graph = self.normalize_coordinates(roof_graph, width, "global")
        desc1 = self.get_graph_feature(roof_graph, features)
        scores, sinkhorn_log_prob, pair_mask, permutation, edge_aux = self._score_roof_graph(
            desc1, norm_graph, features, paddings
        )
        return {
            "det_logits": det_logits,
            "det_outputs": det_outputs,
            "graph": roof_graph,
            "valid_mask": paddings,
            "features": features,
            "desc": desc1,
            "scores": scores,
            "sinkhorn_log_prob": sinkhorn_log_prob,
            "pair_mask": pair_mask,
            "permutation": permutation,
            "edge_aux": edge_aux,
        }
