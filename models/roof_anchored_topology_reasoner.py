import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy
from models.GNN.build_gnn import build_gnn
from models.NMS import NonMaxSuppression
from models.ScoreNet import ScoreNet
from models.poly_backbone_det_v2 import PolySAMBackboneDetV2
from utils.utils import scores_to_permutations, log_optimal_transport


def new_sort_sync_nms_graph(nms_graph, vertices, gt_index, thr, device, nms_num=None):
    B, N, D = nms_graph.shape
    keep_num = N if nms_num is None else min(int(nms_num), N)
    sorted_nms_points = np.zeros((B, keep_num, D), dtype=int)
    valid_mask = np.ones((B, keep_num), dtype=bool)

    nms_graph_np = nms_graph.detach().cpu().numpy()

    for b in range(B):
        sorted_nms = np.zeros((keep_num, D), dtype=int)
        n = vertices[b].shape[0]
        m = nms_graph_np[b].shape[0]

        if n == 0 or m == 0:
            sorted_nms_points[b] = sorted_nms
            continue

        distances = np.linalg.norm(vertices[b][:, None] - nms_graph_np[b], axis=2)
        distances = distances.reshape(n * m, 1)
        distances = np.hstack(
            (
                distances,
                np.repeat(vertices[b], m, axis=0),
                np.tile(nms_graph_np[b], (n, 1)),
            )
        )
        sorted_distances = distances[np.argsort(distances[:, 0])]

        cndd_used = set()
        gt_used = set()
        cndd_mapped = {tuple(cndd): 0 for cndd in nms_graph_np[b]}
        gt_mapped = {tuple(gt): 0 for gt in vertices[b]}

        for d_p in sorted_distances:
            gt_p = tuple((d_p[1], d_p[2]))
            cndd_p = tuple((d_p[3], d_p[4]))
            slot_idx = gt_index[b][gt_p]
            if slot_idx >= keep_num:
                continue

            if d_p[0] < thr:
                if gt_p not in gt_used and cndd_p not in cndd_used:
                    sorted_nms[slot_idx] = list(cndd_p)
                    valid_mask[b, slot_idx] = True
                    gt_used.add(gt_p)
                    cndd_used.add(cndd_p)
                    cndd_mapped[cndd_p] = 1
                    gt_mapped[gt_p] = 1
            else:
                if gt_p not in gt_used:
                    sorted_nms[slot_idx] = list(gt_p)
                    valid_mask[b, slot_idx] = True
                    gt_used.add(gt_p)
                    gt_mapped[gt_p] = 1

        nms_noused = []
        for k, v in cndd_mapped.items():
            if v == 0:
                nms_noused.append(list(k))

        gt_used_index = []
        for k, v in gt_mapped.items():
            if v == 1:
                gt_used_index.append(gt_index[b][k])

        all_indices = set(range(keep_num))
        gt_used_index = [idx for idx in gt_used_index if idx < keep_num]
        nms_pad = list(all_indices - set(gt_used_index))

        for i, index in enumerate(nms_pad[: len(nms_noused)]):
            sorted_nms[index] = nms_noused[i]
            valid_mask[b, index] = True

        sorted_nms_points[b] = sorted_nms

    return torch.from_numpy(sorted_nms_points).to(device), torch.from_numpy(valid_mask).to(device)


class RoofAnchoredTopologyReasoner(nn.Module):
    """
    V2 CHANGE:
    This is a frozen roof-topology prior branch that mimics the role of
    poly_building_2/main_nms.py, but is implemented locally to avoid import
    collisions between projects.

    V3 SIMPLE CHANGE:
    - The prior branch now owns the full roof pipeline:
      roof coord-backbone + roof feature-backbone + roof topology heads.
    - That means roof detection and roof edge prediction are both produced by the
      teacher branch itself, so the student no longer needs a separate roof path.
    """

    def __init__(
        self,
        feature_backbone_cfg,
        coord_backbone_cfg,
        gnn_cfg,
        score_in_channels,
        nms_num,
        correction_radius,
        sorted_nms_graph,
        sinkhorn_iterations,
        device,
        load_pretrained=False,
        pretrained_model_path=None,
        freeze_all=True,
    ):
        super().__init__()
        self.device = device
        self.gnn_type = gnn_cfg.type
        self.correction_radius = float(correction_radius)
        self.sorted_nms_graph = int(sorted_nms_graph)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.nms_num = int(nms_num)

        self.feature_backbone = PolySAMBackboneDetV2(feature_backbone_cfg)
        self.coord_backbone = PolySAMBackboneDetV2(coord_backbone_cfg)
        self.suppression = NonMaxSuppression(self.nms_num)
        if getattr(feature_backbone_cfg, "is_load_pretrained", False):
            self.feature_backbone.load_pretrained(
                feature_backbone_cfg.pretrained_model_path,
                device=device,
                freeze_encoder=getattr(feature_backbone_cfg, "freeze_encoder", False),
            )
        if getattr(coord_backbone_cfg, "is_load_pretrained", False):
            self.coord_backbone.load_pretrained(
                coord_backbone_cfg.pretrained_model_path,
                device=device,
                freeze_encoder=getattr(coord_backbone_cfg, "freeze_encoder", False),
            )

        self.gnn = build_gnn(gnn_cfg)
        self.score_clock = ScoreNet(score_in_channels)
        self.score_count = ScoreNet(score_in_channels)

        if load_pretrained and pretrained_model_path is not None:
            self.load_prefixed_checkpoint(pretrained_model_path, device)

        if freeze_all:
            for param in self.parameters():
                param.requires_grad = False
            self.eval()

    def _extract_detection_logits(self, backbone_output):
        if "corner_gaussian_logit" in backbone_output:
            return backbone_output["corner_gaussian_logit"]
        if "corner_binary_logit" in backbone_output:
            return backbone_output["corner_binary_logit"]
        if "building_mask_logit" in backbone_output:
            return backbone_output["building_mask_logit"]
        raise KeyError("No usable detector head found in roof prior.")

    def load_prefixed_checkpoint(self, model_path, device):
        """
        V2 CHANGE:
        Load only the roof prior related weights from a full main_nms checkpoint.
        Supported prefixes:
        - backbone.
        - gnn.
        - score_clock.
        - score_count.
        """
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        own_state = self.state_dict()
        translated = {}
        prefix_map = {
            "backbone.": "feature_backbone.",
            "gnn.": "gnn.",
            "score_clock.": "score_clock.",
            "score_count.": "score_count.",
        }
        for old_prefix, new_prefix in prefix_map.items():
            for key, value in state_dict.items():
                if key.startswith(old_prefix):
                    new_key = new_prefix + key[len(old_prefix):]
                    if new_key in own_state and own_state[new_key].shape == value.shape:
                        translated[new_key] = value

        missing, unexpected = self.load_state_dict(translated, strict=False)
        print(
            f"[RoofAnchoredTopologyReasoner] loaded {len(translated)} keys from {model_path}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )

    def normalize_coordinates(self, graph, ws, input_type):
        if input_type == "global":
            return graph * 2 / ws - 1
        if input_type == "normalized":
            graph = (graph + 1) * ws / 2
            return torch.clamp(graph, min=0, max=ws - 1)
        raise NotImplementedError(input_type)

    def get_graph_feature(self, graph, descriptors):
        batch_desc = []
        for b in range(graph.shape[0]):
            b_desc = descriptors[b][:, graph[b, :, 0], graph[b, :, 1]]
            batch_desc.append(b_desc.unsqueeze(0))
        return torch.cat(batch_desc, dim=0)

    def forward(self, image, gt_vertices, gt_index, sorted_thr, nms_num):
        # V3 SIMPLE CHANGE: the teacher branch directly predicts roof points.
        with torch.no_grad():
            _, det_outputs = self.coord_backbone(image)
            det_logits = self._extract_detection_logits(det_outputs)
            _, roof_graph, _, _ = self.suppression(det_logits)
        # roof_graph1 = deepcopy(roof_graph)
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

        if self.gnn_type == "geometry_aware_graph_transformer":
            desc, offset = self.gnn(desc1, norm_graph, features, roof_valid_mask)
        else:
            desc, offset = self.gnn(desc1, norm_graph)

        if offset is not None:
            norm_graph = norm_graph + offset * self.correction_radius

        scores_1 = self.score_clock(desc)
        scores_2 = self.score_count(desc)
        scores = scores_1 + torch.transpose(scores_2, 1, 2)
        sinkhorn_log_prob = log_optimal_transport(
            scores, self.sinkhorn_iterations, scores.device
        )

        # Defensive numeric checks: if sinkhorn produced non-finite entries, sanitize
        if not torch.isfinite(sinkhorn_log_prob).all():
            print("[RoofAnchoredTopologyReasoner] Warning: non-finite values in sinkhorn_log_prob detected. Replacing with large negative numbers.")
            sinkhorn_log_prob = torch.where(torch.isfinite(sinkhorn_log_prob), sinkhorn_log_prob, torch.full_like(sinkhorn_log_prob, -1e6))

        mask_row = roof_valid_mask.unsqueeze(-1)
        mask_col = roof_valid_mask.unsqueeze(1)
        pair_mask = mask_row & mask_col
        scores = scores * pair_mask

        # Defensive check on scores before permutation/Hungarian
        if not torch.isfinite(scores).all():
            print("[RoofAnchoredTopologyReasoner] Warning: non-finite values in scores before permutation. Replacing with large negative numbers.")
            scores = torch.where(torch.isfinite(scores), scores, torch.full_like(scores, -1e6))

        permutation = scores_to_permutations(scores)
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
        }
    def predict(self, image, gt_vertices, gt_index, sorted_thr, nms_num):
        # V3 SIMPLE CHANGE: the teacher branch directly predicts roof points.
        
        _, det_outputs = self.coord_backbone(image)
        det_logits = self._extract_detection_logits(det_outputs)
        _, roof_graph, _, paddings = self.suppression(det_logits)
        
        features, _ = self.feature_backbone(image)
        width = image.shape[-1]
        norm_graph = self.normalize_coordinates(roof_graph, width, "global")
        desc1 = self.get_graph_feature(roof_graph, features)
        

        if self.gnn_type == "geometry_aware_graph_transformer":
            desc, offset = self.gnn(desc1, norm_graph, features, paddings)
        else:
            desc, offset = self.gnn(desc1, norm_graph)

        if offset is not None:
            norm_graph = norm_graph + offset * self.correction_radius

        scores_1 = self.score_clock(desc)
        scores_2 = self.score_count(desc)
        scores = scores_1 + torch.transpose(scores_2, 1, 2)
        sinkhorn_log_prob = log_optimal_transport(
            scores, self.sinkhorn_iterations, scores.device
        )

        # Defensive numeric checks: if sinkhorn produced non-finite entries, sanitize
        if not torch.isfinite(sinkhorn_log_prob).all():
            print("[RoofAnchoredTopologyReasoner] Warning: non-finite values in sinkhorn_log_prob detected. Replacing with large negative numbers.")
            sinkhorn_log_prob = torch.where(torch.isfinite(sinkhorn_log_prob), sinkhorn_log_prob, torch.full_like(sinkhorn_log_prob, -1e6))

        mask_row = paddings.unsqueeze(-1)
        mask_col = paddings.unsqueeze(1)   
        combined_mask = mask_row & mask_col  
        scores = scores * combined_mask  
        

        # Defensive check on scores before permutation/Hungarian
        if not torch.isfinite(scores).all():
            print("[RoofAnchoredTopologyReasoner] Warning: non-finite values in scores before permutation. Replacing with large negative numbers.")
            scores = torch.where(torch.isfinite(scores), scores, torch.full_like(scores, -1e6))

        permutation = scores_to_permutations(scores)
        return {
            "det_logits": det_logits,
            "det_outputs": det_outputs,
            "graph": roof_graph,
            # "valid_mask": roof_valid_mask,
            "features": features,
            "desc": desc1,
            "scores": scores,
            "sinkhorn_log_prob": sinkhorn_log_prob,
            "pair_mask": combined_mask,
            "permutation": permutation,
        }
