from contextlib import nullcontext

import torch

from models.GNN.build_gnn import build_gnn
from models.NMS import NonMaxSuppression
from models.ScoreNet_RF import ScoreNet_RF
from models.graph_pairing import build_roof_foot_pair_features
from models.poly_backbone_det_v2 import PolySAMBackboneDetV2
from models.roof_anchored_topology_reasoner import RoofAnchoredTopologyReasoner, deepcopy, new_sort_sync_nms_graph
from utils.utils import log_optimal_transport_dust

def arange_like(x, dim: int):
    return x.new_ones(x.shape[dim]).cumsum(0) - 1


class _PassThroughFootBlock(torch.nn.Module):
    """Disable foot-foot aggregation while preserving the expected block API."""

    def forward(
        self,
        foot_features,
        foot_vec,
        foot_edge_index,
        foot_edge_weight,
        foot_edge_vec,
        foot_edge_visual_feat,
    ):
        return foot_features, foot_vec

class RoofConditionedTopologyReasoning(torch.nn.Module):
    """
    V3 SIMPLE CHANGE SUMMARY:
    1. remove the student roof branch entirely;
    2. keep only the frozen roof teacher branch (`roof_prior`);
    3. keep only the foot detector split into feature-backbone / coord-backbone;
    4. train only the roof-foot matching branch;
    5. roof detection and roof edge prediction both come from the teacher network.
    """

    def __init__(self, config, device):
        super().__init__()
        self.config = config
        self.device = device
        self.thr = config.sorted_nms_graph
        self.sinkhorn_iterations = config.sinkhorn_iterations
        self.suppression = NonMaxSuppression(config.nms)
        # self.suppression2 = NonMaxSuppression(config.nms2)

        # V3 SIMPLE CHANGE: remove separate roof student backbones; roof is owned by roof_prior only.
        self.foot_feature_backbone = PolySAMBackboneDetV2(config.foot_feature_backbone)
        self.foot_coord_backbone = PolySAMBackboneDetV2(config.foot_coord_backbone)

        self._init_backbones()

        # Frozen roof topology prior branch from main_nms. It now also provides roof points.
        self.roof_prior = RoofAnchoredTopologyReasoner(
            feature_backbone_cfg=config.roof_prior.backbone,
            coord_backbone_cfg=config.roof_prior.backbone2,
            gnn_cfg=config.roof_prior.gnn,
            score_in_channels=config.roof_prior.score.params.in_channels,
            nms_num=config.roof_prior.nms,
            correction_radius=config.roof_prior.offset.correction_radius,
            sorted_nms_graph=config.roof_prior.sorted_nms_graph,
            sinkhorn_iterations=config.roof_prior.sinkhorn_iterations,
            device=device,
            load_pretrained=getattr(config.roof_prior, "load_pretrained", False),
            pretrained_model_path=getattr(config.roof_prior, "pretrained_model_path", None),
            freeze_all=getattr(config.roof_prior, "freeze_all", True),
        )
        # === MODIFICATION: Freeze entire roof_prior weights ===
        # Requirement: roof_prior only provides vertex coordinates and permutation.
        # Freeze all weights of roof_prior to prevent any training updates.
        for p in self.roof_prior.parameters():
            p.requires_grad = False
        self.roof_prior.eval()

        # === MODIFICATION: create a separate roof_feature_backbone ===
        # This backbone is a trainable copy of the roof_prior's feature backbone.
        # It will be used to extract features for the roof nodes during
        # roof-foot matching, allowing feature updates while keeping the
        # prior's detection/coordinate behaviour fixed.
        self.roof_feature_backbone = PolySAMBackboneDetV2(config.roof_feature_backbone)
        try:
            # copy weights from the frozen roof_prior's feature backbone
            self.roof_feature_backbone.load_state_dict(
                self.roof_prior.feature_backbone.state_dict(), strict=False
            )
        except Exception as e:
            # If shapes mismatch or loading fails, raise an error so the caller
            # knows the initialization failed and can handle it accordingly.
            raise RuntimeError(
                f"[RoofConditionedTopologyReasoning] Failed to copy roof_prior feature backbone weights: {e}"
            )
        # ensure roof_feature_backbone is trainable
        for p in self.roof_feature_backbone.parameters():
            p.requires_grad = True

        # Trainable cross-layer branch.
        self.side_graph_transformer = build_gnn(config.side_graph_transformer)
        # if hasattr(self.side_graph_transformer, "foot_block"):
        #     # Temporarily disable foot-foot message passing: bottom vertices
        #     # keep their backbone features and only participate in cross rf matching.
        #     self.side_graph_transformer.foot_block = _PassThroughFootBlock()
        self.scorenet_r_to_f = ScoreNet_RF(config.score.params.in_channels)
        self.scorenet_f_to_r = ScoreNet_RF(config.score.params.in_channels)

        if getattr(config, "load_pretrained", False):
            self.load_state_dict(
                torch.load(config.pretrained_model_path, map_location=device, weights_only=True),
                strict=False,
            )

    def _init_backbones(self):
        backbone_cfgs = [
            ("foot_feature_backbone", self.foot_feature_backbone, self.config.foot_feature_backbone, False),
            ("foot_coord_backbone", self.foot_coord_backbone, self.config.foot_coord_backbone, True),
        ]
        for _, module, cfg, default_freeze in backbone_cfgs:
            if getattr(cfg, "is_load_pretrained", False):
                module.load_pretrained(
                    cfg.pretrained_model_path,
                    device=self.device,
                    freeze_encoder=getattr(cfg, "freeze_encoder", False),
                )
            if getattr(cfg, "freeze_all", default_freeze):
                module.freeze_all()

    def _configure_roof_prior_trainability(self):
        # Train roof prior except the roof coord backbone (backbone2).
        for name, param in self.roof_prior.named_parameters():
            if name.startswith("coord_backbone."):
                param.requires_grad = False
            else:
                param.requires_grad = True
        self.roof_prior.coord_backbone.eval()

    def _run_roof_prior(self, image, roof_gt_vertices, roof_gt_index):
        return self.roof_prior(
            image=image,
            gt_vertices=roof_gt_vertices,
            gt_index=roof_gt_index,
            sorted_thr=self.thr,
            nms_num=self.config.nms,
        )
    def _run_roof_prior_predict(self, image, roof_gt_vertices, roof_gt_index):
        return self.roof_prior.predict(
            image=image,
            gt_vertices=roof_gt_vertices,
            gt_index=roof_gt_index,
            sorted_thr=self.thr,
            nms_num=self.config.nms,
        )

    def _extract_detection_logits(self, backbone_output):
        if "corner_gaussian_logit" in backbone_output:
            return backbone_output["corner_gaussian_logit"]
        if "corner_binary_logit" in backbone_output:
            return backbone_output["corner_binary_logit"]
        if "building_mask_logit" in backbone_output:
            return backbone_output["building_mask_logit"]
        raise KeyError("No usable detector head found.")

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

    def score(self, roof_desc, foot_desc):
        batch_size = roof_desc.shape[0]
        num_roof = roof_desc.shape[-1]
        num_foot = foot_desc.shape[-1]
        score_r2f = torch.zeros([batch_size, num_roof, num_foot], device=roof_desc.device)
        score_f2r = torch.zeros([batch_size, num_foot, num_roof], device=roof_desc.device)
        for b in range(batch_size):
            combined_desc = build_roof_foot_pair_features(roof_desc[b], foot_desc[b])
            if combined_desc.shape[2] == 0:
                continue
            score_r2f[b] = self.scorenet_r_to_f(combined_desc).squeeze(0)
            reverse_desc = build_roof_foot_pair_features(foot_desc[b], roof_desc[b])
            score_f2r[b] = self.scorenet_f_to_r(reverse_desc).squeeze(0)
        return score_r2f, score_f2r

    def _run_coord_backbone(self, image, coord_backbone):
        # The original V2 keeps this detector frozen. Fine-tuning experiments
        # can enable gradients without changing the default V2 behaviour.
        train_foot_detector = bool(
            getattr(self.config, "train_foot_coord_backbone", False)
        )
        grad_context = nullcontext() if train_foot_detector else torch.no_grad()
        with grad_context:
            _, det_outputs = coord_backbone(image)
            det_logits = self._extract_detection_logits(det_outputs)
            _, graph, _, paddings = self.suppression(det_logits)
        return det_outputs, det_logits, graph, paddings

    def forward(self, data):
        image = torch.stack(data[0]).to(self.device)
        roof_gt_vertices = data[1]
        roof_gt_index = data[2]
        foot_gt_vertices = data[4]
        foot_gt_index = data[5]

        # V3 SIMPLE CHANGE: roof teacher runs the complete roof pipeline.
        roof_prior_out = self._run_roof_prior(image, roof_gt_vertices, roof_gt_index)
        roof_det_logits = roof_prior_out["det_logits"]
        roof_det_outputs = roof_prior_out["det_outputs"]
        roof_graph = roof_prior_out["graph"]
        roof_valid_mask = roof_prior_out["valid_mask"]
        # do NOT use roof_prior's internal features: use the separate
        # trainable `roof_feature_backbone` to extract features for matching
        roof_prior_permutation = roof_prior_out["permutation"]
        roof_sinkhorn_log_prob = roof_prior_out["sinkhorn_log_prob"]

        # Compute feature maps: foot features (trainable) and roof features
        # extracted by the new trainable `roof_feature_backbone` (copied
        # from roof_prior at init).
        foot_features_map, _ = self.foot_feature_backbone(image)
        roof_features_map, _ = self.roof_feature_backbone(image)

        # Foot coordinates still come from frozen detector branch.
        foot_det_outputs, foot_det_logits, foot_graph, foot_paddings = self._run_coord_backbone(image, self.foot_coord_backbone)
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

        # Extract roof node descriptors from the roof feature map using the
        # coordinates produced by the (frozen) roof_prior. These descriptors
        # are trainable because `roof_feature_backbone` is trainable.
        roof_features = self.get_graph_feature(roof_graph, roof_features_map)
        roof_features = roof_features * roof_valid_mask.unsqueeze(1).float()
        roof_graph = self.normalize_coordinates(roof_graph, 512, "global")
        sorted_foot_graph = self.normalize_coordinates(sorted_foot_graph, 512, "global")
        # RF GNN consumes roof node descriptors and foot node descriptors.
        rf_roof_desc, rf_foot_desc = self.side_graph_transformer(
            roof_features,
            foot_features,
            roof_graph,
            sorted_foot_graph,
            roof_prior_permutation,
            roof_features_map,
            foot_features_map,
        )

        score_r2f, score_f2r = self.score(rf_roof_desc, rf_foot_desc)
        rf_scores = score_r2f + score_f2r.transpose(1, 2)
        # === NUMERIC SAFETY: sanitize and clamp scores to avoid NaN in Sinkhorn ===
        # if not torch.isfinite(rf_scores).all():
        #     # log basic diagnostics so we can trace the source
        #     finite_mask = torch.isfinite(rf_scores)
        #     num_total = rf_scores.numel()
        #     num_finite = finite_mask.sum().item()
        #     # Compute min/max over finite entries (torch.nanmin/nanmax may not exist)
        #     finite_vals = rf_scores[finite_mask]
        #     if finite_vals.numel() > 0:
        #         mins = finite_vals.min()
        #         maxs = finite_vals.max()
        #         mins_val = mins.item()
        #         maxs_val = maxs.item()
        #     else:
        #         mins_val = float('nan')
        #         maxs_val = float('nan')
        #     print(f"[RoofConditionedTopologyReasoning] Warning: non-finite rf_scores detected: {num_finite}/{num_total} finite; min={mins_val} max={maxs_val}")
        #     rf_scores = torch.nan_to_num(rf_scores, nan=-1e6, posinf=1e6, neginf=-1e6)

        # # Clamp scores to a reasonable range to prevent extreme logits
        rf_scores = rf_scores.clamp(min=-50.0, max=50.0)
        rf_sinkhorn_log_prob = log_optimal_transport_dust(
            rf_scores, self.sinkhorn_iterations, self.device
        )
        max0, max1 = rf_sinkhorn_log_prob[:, :-1, :-1].max(2), rf_sinkhorn_log_prob[:, :-1, :-1].max(1)
        indices0, indices1 = max0.indices, max1.indices
        mutual0 = arange_like(indices0, 1)[None] == indices1.gather(1, indices0)
        mutual1 = arange_like(indices1, 1)[None] == indices0.gather(1, indices1)
        zero = rf_scores.new_tensor(0)
        mscores0 = torch.where(mutual0, max0.values.exp(), zero)
        mscores1 = torch.where(mutual1, mscores0.gather(1, indices1), zero)
        # valid0 = mutual0 & (mscores0 > 0.02)
        valid0 = mutual0 & (mscores0 > 0)
        # print(mscores0)
        valid1 = mutual1 & valid0.gather(1, indices1)
        indices0 = torch.where(valid0, indices0, indices0.new_tensor(-1))
        indices1 = torch.where(valid1, indices1, indices1.new_tensor(-1))

        B,N,M = rf_scores.shape

        # method1: 直接构建rf_permutation矩阵
        rf_permutation = torch.zeros_like(rf_sinkhorn_log_prob, dtype=torch.bool,device=self.device)
        valid_mask = (indices0 != -1)
        batch_idx = torch.arange(B, device=self.device).view(B, 1).expand(-1, N)
        query_idx = torch.arange(N, device=self.device).view(1, N).expand(B, -1)
        valid_ref_idx = indices0.clone()
        valid_ref_idx[~valid_mask] = 0 
        rf_permutation[batch_idx[valid_mask], 
                query_idx[valid_mask], 
                valid_ref_idx[valid_mask]] = 1.0
        roof_graph = self.normalize_coordinates(roof_graph, 512, "normalized")
        sorted_foot_graph = self.normalize_coordinates(sorted_foot_graph, 512, "normalized")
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
        }
    def dual_score_predict(self, data):
        image = torch.stack(data[0]).to(self.device) 
        H,W = image.shape[2],image.shape[3]
        roof_gt_permutation_matrix = torch.stack(data[3]).to(self.device)
        roof_gt_vertices = data[1]
        foot_gt_vertices = data[4]
        roof_gt_index = data[2]
        foot_gt_index = data[5]
        roof_prior_out = self._run_roof_prior_predict(image, roof_gt_vertices, roof_gt_index)
        roof_graph = roof_prior_out["graph"]
        roof_prior_permutation = roof_prior_out["permutation"]
        foot_features_map, _ = self.foot_feature_backbone(image)
        roof_features_map, _ = self.roof_feature_backbone(image)
        foot_det_outputs, foot_det_logits, foot_graph, foot_paddings = self._run_coord_backbone(image, self.foot_coord_backbone)
        foot_features = self.get_graph_feature(foot_graph, foot_features_map)

        roof_features = self.get_graph_feature(roof_graph, roof_features_map)
        # roof_features = roof_features * roof_valid_mask.unsqueeze(1).float()
        roof_graph = self.normalize_coordinates(roof_graph, 512, "global")
        foot_graph = self.normalize_coordinates(foot_graph, 512, "global")
        # RF GNN consumes roof node descriptors and foot node descriptors.
        rf_roof_desc, rf_foot_desc = self.side_graph_transformer(
            roof_features,
            foot_features,
            roof_graph,
            foot_graph,
            roof_prior_permutation,
            roof_features_map,
            foot_features_map,
        )

        score_r2f, score_f2r = self.score(rf_roof_desc, rf_foot_desc)
        rf_scores = score_r2f + score_f2r.transpose(1, 2)
        # === NUMERIC SAFETY: sanitize and clamp scores to avoid NaN in Sinkhorn ===
        # if not torch.isfinite(rf_scores).all():
        #     # log basic diagnostics so we can trace the source
        #     finite_mask = torch.isfinite(rf_scores)
        #     num_total = rf_scores.numel()
        #     num_finite = finite_mask.sum().item()
        #     # Compute min/max over finite entries (torch.nanmin/nanmax may not exist)
        #     finite_vals = rf_scores[finite_mask]
        #     if finite_vals.numel() > 0:
        #         mins = finite_vals.min()
        #         maxs = finite_vals.max()
        #         mins_val = mins.item()
        #         maxs_val = maxs.item()
        #     else:
        #         mins_val = float('nan')
        #         maxs_val = float('nan')
        #     print(f"[RoofConditionedTopologyReasoning] Warning: non-finite rf_scores detected: {num_finite}/{num_total} finite; min={mins_val} max={maxs_val}")
        #     rf_scores = torch.nan_to_num(rf_scores, nan=-1e6, posinf=1e6, neginf=-1e6)

        # # Clamp scores to a reasonable range to prevent extreme logits
        rf_scores = rf_scores.clamp(min=-50.0, max=50.0)
        rf_sinkhorn_log_prob = log_optimal_transport_dust(
            rf_scores, self.sinkhorn_iterations, self.device
        )
        

        # sorted_roof_graph = self.normalize_coordinates(sorted_roof_graph, W, "global")
        # sorted_foot_graph = self.normalize_coordinates(sorted_foot_graph, W, "global")

        
        
        max0, max1 = rf_sinkhorn_log_prob[:, :-1, :-1].max(2), rf_sinkhorn_log_prob[:, :-1, :-1].max(1)
        indices0, indices1 = max0.indices, max1.indices
        mutual0 = arange_like(indices0, 1)[None] == indices1.gather(1, indices0)
        mutual1 = arange_like(indices1, 1)[None] == indices0.gather(1, indices1)
        zero = rf_scores.new_tensor(0)
        mscores0 = torch.where(mutual0, max0.values.exp(), zero)
        mscores1 = torch.where(mutual1, mscores0.gather(1, indices1), zero)
        # valid0 = mutual0 & (mscores0 > 0.02)
        valid0 = mutual0 & (mscores0 > 0)
        # print(mscores0)
        valid1 = mutual1 & valid0.gather(1, indices1)
        indices0 = torch.where(valid0, indices0, indices0.new_tensor(-1))
        indices1 = torch.where(valid1, indices1, indices1.new_tensor(-1))

        B,N,M = rf_scores.shape

        # method1: 直接构建rf_permutation矩阵
        rf_permutation = torch.zeros_like(rf_sinkhorn_log_prob, dtype=torch.bool,device=self.device)
        valid_mask = (indices0 != -1)
        batch_idx = torch.arange(B, device=self.device).view(B, 1).expand(-1, N)
        query_idx = torch.arange(N, device=self.device).view(1, N).expand(B, -1)
        valid_ref_idx = indices0.clone()
        valid_ref_idx[~valid_mask] = 0 
        rf_permutation[batch_idx[valid_mask], 
                query_idx[valid_mask], 
                valid_ref_idx[valid_mask]] = 1.0

        roof_graph = self.normalize_coordinates(roof_graph, 512, "normalized")
        foot_graph = self.normalize_coordinates(foot_graph, 512, "normalized")
        # sorted_roof_graph = self.normalize_coordinates(sorted_roof_graph, W, "normalized")
        # sorted_foot_graph = self.normalize_coordinates(sorted_foot_graph, W, "normalized")
        return {
            
            "foot_det_logits": foot_det_logits,
            "foot_det_outputs": foot_det_outputs,
            
            "rf_sinkhorn_log_prob": rf_sinkhorn_log_prob,
            "roof_permutation": roof_prior_permutation,
            
            "roof_graph": roof_graph,
            "foot_graph": foot_graph,
            "rf_permutation": rf_permutation,
        }
        # return roof_vertex_mask,foot_vertex_mask,rf_sinkhorn_log_prob,roof_sinkhorn_log_prob,sorted_roof_graph,sorted_foot_graph,rf_permutation,roof_permutation
