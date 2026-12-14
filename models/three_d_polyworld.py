import torch
import torch.nn as nn

import models.roof_conditioned_topology_reasoning as roof_conditioned_topology_reasoning
from models.roof_conditioned_topology_reasoning import RoofConditionedTopologyReasoning as _RoofConditionedTopologyReasoning
from models.roof_conditioned_topology_reasoning import arange_like, new_sort_sync_nms_graph
from models.edge_augmented_roof_topology_reasoner import EdgeAugmentedRoofTopologyReasoner
from utils.utils import log_optimal_transport_dust


class SideEdgeScoreHead(nn.Module):
    def __init__(self, node_channels, hidden_channels=None):
        super().__init__()
        hidden_channels = node_channels if hidden_channels is None else hidden_channels
        edge_channels = node_channels * 4 + 3
        self.net = nn.Sequential(
            nn.LayerNorm(edge_channels),
            nn.Linear(edge_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, edge_attr):
        return self.net(edge_attr).squeeze(-1)


class ThreeDPolyWorld(_RoofConditionedTopologyReasoning):
    """RF top-bottom matcher with edge-aux roof prior and RF edge head."""

    def __init__(self, config, device):
        old_roof_prior_cls = roof_conditioned_topology_reasoning.RoofAnchoredTopologyReasoner
        roof_conditioned_topology_reasoning.RoofAnchoredTopologyReasoner =  EdgeAugmentedRoofTopologyReasoner
        try:
            super().__init__(config, device)
        finally:
            roof_conditioned_topology_reasoning.RoofAnchoredTopologyReasoner = old_roof_prior_cls

        edge_score_cfg = getattr(config, "edge_score", None)
        node_channels = int(getattr(config.side_graph_transformer, "hidden_channels", config.score.params.in_channels // 2))
        hidden_channels = (
            int(getattr(edge_score_cfg, "hidden_channels", node_channels))
            if edge_score_cfg is not None
            else node_channels
        )
        self.side_edge_score_scale = (
            float(getattr(edge_score_cfg, "scale", 0.1))
            if edge_score_cfg is not None
            else 0.1
        )
        self.side_edge_score_head = SideEdgeScoreHead(node_channels, hidden_channels)

    def _align_foot_graph_to_roof_count(self, foot_graph, foot_paddings, num_roof):
        num_foot = foot_graph.shape[1]
        if num_foot == num_roof:
            return foot_graph, foot_paddings
        if num_foot > num_roof:
            return foot_graph[:, :num_roof], foot_paddings[:, :num_roof]

        pad_count = num_roof - num_foot
        pad_graph = foot_graph[:, -1:].repeat(1, pad_count, 1)
        pad_mask = foot_paddings.new_zeros(foot_paddings.shape[0], pad_count)
        return (
            torch.cat([foot_graph, pad_graph], dim=1),
            torch.cat([foot_paddings, pad_mask], dim=1),
        )

    def _build_rf_edge_attr(self, roof_desc, foot_desc, roof_graph, foot_graph):
        roof_node = roof_desc.permute(0, 2, 1)
        foot_node = foot_desc.permute(0, 2, 1)
        roof_pair = roof_node.unsqueeze(2).expand(-1, -1, foot_node.shape[1], -1)
        foot_pair = foot_node.unsqueeze(1).expand(-1, roof_node.shape[1], -1, -1)
        coord_delta = foot_graph.unsqueeze(1) - roof_graph.unsqueeze(2)
        coord_dist = torch.norm(coord_delta, dim=-1, keepdim=True)
        return torch.cat(
            [
                roof_pair,
                foot_pair,
                roof_pair * foot_pair,
                torch.abs(roof_pair - foot_pair),
                coord_delta,
                coord_dist,
            ],
            dim=-1,
        )

    def _add_side_edge_scores(
        self,
        rf_scores,
        rf_roof_desc,
        rf_foot_desc,
        roof_graph,
        foot_graph,
        roof_valid_mask=None,
        foot_valid_mask=None,
    ):
        edge_attr = self._build_rf_edge_attr(rf_roof_desc, rf_foot_desc, roof_graph, foot_graph)
        edge_logits_dense = self.side_edge_score_head(edge_attr)
        if roof_valid_mask is not None:
            edge_logits_dense = edge_logits_dense * roof_valid_mask.unsqueeze(-1).float()
        if foot_valid_mask is not None:
            edge_logits_dense = edge_logits_dense * foot_valid_mask.unsqueeze(1).float()
        scores = rf_scores + self.side_edge_score_scale * edge_logits_dense

        B, N, M = edge_logits_dense.shape
        batch_idx = torch.arange(B, device=edge_logits_dense.device).view(B, 1, 1).expand(B, N, M)
        roof_idx = torch.arange(N, device=edge_logits_dense.device).view(1, N, 1).expand(B, N, M)
        foot_idx = torch.arange(M, device=edge_logits_dense.device).view(1, 1, M).expand(B, N, M)
        valid = torch.ones_like(edge_logits_dense, dtype=torch.bool)
        if roof_valid_mask is not None:
            valid = valid & roof_valid_mask.unsqueeze(-1)
        if foot_valid_mask is not None:
            valid = valid & foot_valid_mask.unsqueeze(1)

        edge_aux = {
            "edge_logits": edge_logits_dense[valid],
            "batch_idx": batch_idx[valid],
            "roof_idx": roof_idx[valid],
            "foot_idx": foot_idx[valid],
            "dense_logits": edge_logits_dense,
        }
        return scores, edge_aux

    def _decode_side_permutation(self, rf_scores, rf_sinkhorn_log_prob):
        max0, max1 = rf_sinkhorn_log_prob[:, :-1, :-1].max(2), rf_sinkhorn_log_prob[:, :-1, :-1].max(1)
        indices0, indices1 = max0.indices, max1.indices
        mutual0 = arange_like(indices0, 1)[None] == indices1.gather(1, indices0)
        mutual1 = arange_like(indices1, 1)[None] == indices0.gather(1, indices1)
        zero = rf_scores.new_tensor(0)
        mscores0 = torch.where(mutual0, max0.values.exp(), zero)
        valid0 = mutual0 & (mscores0 > 0)
        valid1 = mutual1 & valid0.gather(1, indices1)
        indices0 = torch.where(valid0, indices0, indices0.new_tensor(-1))
        indices1 = torch.where(valid1, indices1, indices1.new_tensor(-1))

        B, N, _ = rf_scores.shape
        rf_permutation = torch.zeros_like(rf_sinkhorn_log_prob, dtype=torch.bool, device=self.device)
        valid_mask = indices0 != -1
        batch_idx = torch.arange(B, device=self.device).view(B, 1).expand(-1, N)
        query_idx = torch.arange(N, device=self.device).view(1, N).expand(B, -1)
        valid_ref_idx = indices0.clone()
        valid_ref_idx[~valid_mask] = 0
        rf_permutation[
            batch_idx[valid_mask],
            query_idx[valid_mask],
            valid_ref_idx[valid_mask],
        ] = 1.0
        return rf_permutation

    def forward(self, data):
        image = torch.stack(data[0]).to(self.device)
        roof_gt_vertices = data[1]
        roof_gt_index = data[2]
        foot_gt_vertices = data[4]
        foot_gt_index = data[5]

        roof_prior_out = self._run_roof_prior(image, roof_gt_vertices, roof_gt_index)
        roof_det_logits = roof_prior_out["det_logits"]
        roof_det_outputs = roof_prior_out["det_outputs"]
        roof_graph = roof_prior_out["graph"]
        roof_valid_mask = roof_prior_out["valid_mask"]
        roof_prior_permutation = roof_prior_out["permutation"]
        roof_sinkhorn_log_prob = roof_prior_out["sinkhorn_log_prob"]

        foot_features_map, _ = self.foot_feature_backbone(image)
        roof_features_map, _ = self.roof_feature_backbone(image)

        foot_det_outputs, foot_det_logits, foot_graph, _ = self._run_coord_backbone(
            image, self.foot_coord_backbone
        )
        sorted_foot_graph, foot_valid_mask = new_sort_sync_nms_graph(
            foot_graph,
            foot_gt_vertices,
            foot_gt_index,
            thr=self.thr,
            device=self.device,
            nms_num=getattr(self.config, "nms", None),
        )
        foot_features = self.get_graph_feature(sorted_foot_graph, foot_features_map)
        foot_features = foot_features * foot_valid_mask.unsqueeze(1).float()

        roof_features = self.get_graph_feature(roof_graph, roof_features_map)
        roof_features = roof_features * roof_valid_mask.unsqueeze(1).float()
        norm_roof_graph = self.normalize_coordinates(roof_graph, 512, "global")
        norm_foot_graph = self.normalize_coordinates(sorted_foot_graph, 512, "global")

        rf_roof_desc, rf_foot_desc = self.side_graph_transformer(
            roof_features,
            foot_features,
            norm_roof_graph,
            norm_foot_graph,
            roof_prior_permutation,
            roof_features_map,
            foot_features_map,
        )

        score_r2f, score_f2r = self.score(rf_roof_desc, rf_foot_desc)
        rf_scores = score_r2f + score_f2r.transpose(1, 2)
        rf_scores, rf_edge_aux = self._add_side_edge_scores(
            rf_scores,
            rf_roof_desc,
            rf_foot_desc,
            norm_roof_graph,
            norm_foot_graph,
            roof_valid_mask,
            foot_valid_mask,
        )
        rf_scores = rf_scores.clamp(min=-50.0, max=50.0)
        rf_sinkhorn_log_prob = log_optimal_transport_dust(
            rf_scores, self.sinkhorn_iterations, self.device
        )
        rf_permutation = self._decode_side_permutation(rf_scores, rf_sinkhorn_log_prob)

        roof_graph = self.normalize_coordinates(norm_roof_graph, 512, "normalized")
        sorted_foot_graph = self.normalize_coordinates(norm_foot_graph, 512, "normalized")
        return {
            "roof_det_logits": roof_det_logits,
            "roof_det_outputs": roof_det_outputs,
            "foot_det_logits": foot_det_logits,
            "foot_det_outputs": foot_det_outputs,
            "roof_sinkhorn_log_prob": roof_sinkhorn_log_prob,
            "rf_sinkhorn_log_prob": rf_sinkhorn_log_prob,
            "roof_permutation": roof_prior_permutation,
            "roof_prior_permutation": roof_prior_permutation,
            "roof_pair_mask": roof_prior_out["pair_mask"],
            "roof_graph": roof_graph,
            "foot_graph": sorted_foot_graph,
            "roof_valid_mask": roof_valid_mask,
            "foot_valid_mask": foot_valid_mask,
            "rf_permutation": rf_permutation,
            "rf_edge_aux": rf_edge_aux,
        }

    def dual_score_predict(self, data):
        image = torch.stack(data[0]).to(self.device)
        roof_gt_vertices = data[1]
        foot_gt_vertices = data[4]
        roof_gt_index = data[2]
        foot_gt_index = data[5]
        roof_prior_out = self._run_roof_prior_predict(image, roof_gt_vertices, roof_gt_index)
        roof_graph = roof_prior_out["graph"]
        roof_prior_permutation = roof_prior_out["permutation"]

        foot_features_map, _ = self.foot_feature_backbone(image)
        roof_features_map, _ = self.roof_feature_backbone(image)
        foot_det_outputs, foot_det_logits, foot_graph, foot_paddings = self._run_coord_backbone(
            image, self.foot_coord_backbone
        )
        foot_graph, foot_paddings = self._align_foot_graph_to_roof_count(
            foot_graph,
            foot_paddings,
            roof_graph.shape[1],
        )
        roof_paddings = torch.ones(
            roof_graph.shape[:2],
            dtype=torch.bool,
            device=roof_graph.device,
        )
        foot_features = self.get_graph_feature(foot_graph, foot_features_map)
        roof_features = self.get_graph_feature(roof_graph, roof_features_map)
        norm_roof_graph = self.normalize_coordinates(roof_graph, 512, "global")
        norm_foot_graph = self.normalize_coordinates(foot_graph, 512, "global")

        rf_roof_desc, rf_foot_desc = self.side_graph_transformer(
            roof_features,
            foot_features,
            norm_roof_graph,
            norm_foot_graph,
            roof_prior_permutation,
            roof_features_map,
            foot_features_map,
        )

        score_r2f, score_f2r = self.score(rf_roof_desc, rf_foot_desc)
        rf_scores = score_r2f + score_f2r.transpose(1, 2)
        rf_scores, rf_edge_aux = self._add_side_edge_scores(
            rf_scores,
            rf_roof_desc,
            rf_foot_desc,
            norm_roof_graph,
            norm_foot_graph,
            None,
            foot_paddings,
        )
        rf_scores = rf_scores.clamp(min=-50.0, max=50.0)
        rf_sinkhorn_log_prob = log_optimal_transport_dust(
            rf_scores, self.sinkhorn_iterations, self.device
        )
        rf_permutation = self._decode_side_permutation(rf_scores, rf_sinkhorn_log_prob)

        roof_graph = self.normalize_coordinates(norm_roof_graph, 512, "normalized")
        foot_graph = self.normalize_coordinates(norm_foot_graph, 512, "normalized")
        return {
            "foot_det_logits": foot_det_logits,
            "foot_det_outputs": foot_det_outputs,
            "rf_sinkhorn_log_prob": rf_sinkhorn_log_prob,
            "roof_permutation": roof_prior_permutation,
            "roof_graph": roof_graph,
            "foot_graph": foot_graph,
            "roof_valid_mask": roof_paddings,
            "foot_valid_mask": foot_paddings,
            "rf_permutation": rf_permutation,
            "rf_edge_aux": rf_edge_aux,
        }

    def predict(self, data):
        return self.dual_score_predict(data)
