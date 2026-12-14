import argparse
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml
from box import Box
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from data.building_graph_dataset import build_building_graph_dataset as build_dataset_aug, collate_fn
from models.three_d_polyworld import ThreeDPolyWorld
# from utils.edge_metrics_v2 import (
#     accumulate_stats,
#     counts_to_prf,
#     edge_detection_stats,
#     init_count_stats,
#     permutation_to_undirected_edges,
#     point_detection_stats,
#     rf_gt_matrix_to_side_edges,
#     rf_logprob_to_side_edges,
# )


class DiceLoss(torch.nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dims)
        union = probs.sum(dims) + targets.sum(dims)
        dice = (2 * intersection + self.eps) / (union + self.eps)
        return 1 - dice.mean()


class SigmoidFocalLoss(torch.nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * ((1 - pt) ** self.gamma) * bce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class WeightedMSELoss(torch.nn.Module):
    def __init__(self, positive_weight=4.0):
        super().__init__()
        self.positive_weight = positive_weight

    def forward(self, logits, targets):
        preds = torch.sigmoid(logits)
        weights = 1.0 + self.positive_weight * targets
        return ((preds - targets) ** 2 * weights).mean()


class MultiTaskDetLoss(torch.nn.Module):
    def __init__(self, mask_weight=1.0, corner_weight=2.0, gaussian_weight=2.0):
        super().__init__()
        self.mask_bce = torch.nn.BCEWithLogitsLoss()
        self.mask_dice = DiceLoss()
        self.corner_focal = SigmoidFocalLoss(alpha=0.75, gamma=2.0)
        self.gaussian_loss = WeightedMSELoss(positive_weight=6.0)
        self.mask_weight = mask_weight
        self.corner_weight = corner_weight
        self.gaussian_weight = gaussian_weight

    def forward(self, outputs, batch):
        building = batch["building_mask"].unsqueeze(1)
        corner_binary = batch["corner_binary"].unsqueeze(1)
        corner_gaussian = batch["corner_gaussian"].unsqueeze(1)

        mask_loss = self.mask_bce(outputs["building_mask_logit"], building)
        mask_loss = mask_loss + self.mask_dice(outputs["building_mask_logit"], building)
        corner_loss = self.corner_focal(outputs["corner_binary_logit"], corner_binary)
        gaussian_loss = self.gaussian_loss(
            outputs["corner_gaussian_logit"], corner_gaussian
        )
        total = (
            self.mask_weight * mask_loss
            + self.corner_weight * corner_loss
            + self.gaussian_weight * gaussian_loss
        )
        return total, {
            "mask": mask_loss.detach(),
            "corner": corner_loss.detach(),
            "gaussian": gaussian_loss.detach(),
        }


def compute_rf_edge_aux_loss(edge_aux, rf_gt_permutation, pos_weight=20.0, use_dust=True):
    if edge_aux is None:
        return rf_gt_permutation.new_tensor(0.0)

    edge_logits = edge_aux["edge_logits"]
    batch_idx = edge_aux["batch_idx"]
    roof_idx = edge_aux["roof_idx"]
    foot_idx = edge_aux["foot_idx"]

    valid = (
        (batch_idx >= 0)
        & (batch_idx < rf_gt_permutation.shape[0])
        & (roof_idx >= 0)
        & (roof_idx < rf_gt_permutation.shape[1])
        & (foot_idx >= 0)
        & (foot_idx < rf_gt_permutation.shape[2])
    )
    if not use_dust:
        valid = valid & (roof_idx < rf_gt_permutation.shape[1] - 1)
        valid = valid & (foot_idx < rf_gt_permutation.shape[2] - 1)
    if not valid.any():
        return edge_logits.sum() * 0.0

    labels = rf_gt_permutation[
        batch_idx[valid],
        roof_idx[valid],
        foot_idx[valid],
    ].float()
    pos_weight_tensor = edge_logits.new_tensor([float(pos_weight)])
    return torch.nn.functional.binary_cross_entropy_with_logits(
        edge_logits[valid],
        labels,
        pos_weight=pos_weight_tensor,
    )


# ==================== V2 GENERALIZATION CHANGE: matching loss upgrade ====================
# 旧版匹配损失只提升 GT 正样本位置的 log-prob：
#   loss = -mean(log_prob[pos])
# 这样虽然能让 GT 位置分数变高，但不会显式压低错误匹配位置，
# 容易出现“训练损失不高，但测试解码后错误边很多”的问题。
#
# 这里改为：
# 1. 保留正样本 log-prob 提升项；
# 2. 额外加入困难负样本抑制项，只挑选分数最高的一部分负样本；
# 3. 用 neg_weight / neg_pos_ratio 控制负样本影响，避免被海量零样本淹没。
# def compute_matching_loss_with_hard_negatives(
#     log_prob,
#     gt_perm,
#     neg_weight=0.25,
#     neg_pos_ratio=3.0,
#     eps=1e-6,
# ):
#     # Ensure boolean masks
#     gt_perm = gt_perm.bool()
#     pos_mask = gt_perm
#     neg_mask = ~gt_perm

#     # Prevent extreme log_prob values from producing prob==1 or Inf
#     # clamp log_prob into a reasonable range before exponentiation
#     if not torch.isfinite(log_prob).all():
#         n_total = log_prob.numel()
#         n_finite = torch.isfinite(log_prob).sum().item()
#         print(f"[compute_matching_loss] Warning: non-finite entries in log_prob: {n_finite}/{n_total} are finite")
#         log_prob = torch.nan_to_num(log_prob, nan=-50.0, posinf=50.0, neginf=-50.0)

#     log_prob = torch.clamp(log_prob, min=-50.0, max=0.0)
#     prob = torch.exp(log_prob).clamp(min=eps, max=1.0 - eps)

#     # Positive loss: maximize log-prob on GT positions
#     if pos_mask.any():
#         pos_loss = -torch.mean(log_prob[pos_mask])
#         num_pos = int(pos_mask.sum().item())
#     else:
#         pos_loss = log_prob.new_tensor(0.0)
#         num_pos = 0

#     neg_probs = prob[neg_mask]

#     # Stable negative loss computation using log1p(-p)
#     if neg_probs.numel() > 0 and num_pos > 0:
#         num_keep = min(neg_probs.numel(), max(1, int(num_pos * neg_pos_ratio)))
#         hard_neg_probs, _ = torch.topk(neg_probs, k=num_keep, largest=True)
#         hard_neg_probs = hard_neg_probs.clamp(min=0.0, max=1.0 - eps)
#         # log1p(-p) is numerically stable for p near 0 or 1
#         neg_loss = -torch.mean(torch.log1p(-hard_neg_probs))
#     elif neg_probs.numel() > 0:
#         neg_probs = neg_probs.clamp(min=0.0, max=1.0 - eps)
#         neg_loss = -torch.mean(torch.log1p(-neg_probs))
#     else:
#         neg_loss = log_prob.new_tensor(0.0)

#     total = pos_loss + neg_weight * neg_loss
#     return total, {
#         "pos": pos_loss.detach(),
#         "neg": neg_loss.detach(),
#         "num_pos": num_pos,
#     }


def save_checkpoint(epoch, model, optimizer, save_path):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(checkpoint, save_path)


def sync_loss(list_tensor, device):
    sync_tensor = torch.tensor(list_tensor, device=device)
    dist.all_reduce(sync_tensor, op=dist.ReduceOp.SUM)
    sync_tensor /= dist.get_world_size()
    return sync_tensor


# def sync_count_stats(stats, device):
#     # V2 METRIC CHANGE: synchronize TP / FP / FN counts across DDP workers.
#     tensor = torch.tensor([stats["tp"], stats["fp"], stats["fn"]], device=device, dtype=torch.float32)
#     dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
#     return {"tp": int(tensor[0].item()), "fp": int(tensor[1].item()), "fn": int(tensor[2].item())}


def get_param_groups_v2(
    model,
    lr,
    weight_decay,
    foot_coord_lr_scale=0.1,
):
    """
    V2 RESTORE CHANGE:
    - roof_prior except coord_backbone trains with lower lr;
    - foot feature-backbone trains with lower lr;
    - foot coord-backbone remains frozen unless a low-lr scale is provided;
    - rf matching branch uses base lr.
    """
    roof_prior_params = []
    feature_backbone_params = []
    foot_coord_backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "foot_coord_backbone" in name and foot_coord_lr_scale is not None:
            foot_coord_backbone_params.append(param)
            continue
        elif "coord_backbone" in name:
            continue
        if "roof_prior" in name:
            roof_prior_params.append(param)
        elif "feature_backbone" in name:
            feature_backbone_params.append(param)
        else:
            other_params.append(param)

    roof_prior_lr_scale = 0.01
    feature_lr_scale = 1
    param_groups = [
        {"params": roof_prior_params, "lr": roof_prior_lr_scale * lr},
        {"params": feature_backbone_params, "lr": feature_lr_scale * lr},
        {"params": other_params, "lr": lr},
    ]
    if foot_coord_backbone_params:
        param_groups.append(
            {
                "params": foot_coord_backbone_params,
                "lr": float(foot_coord_lr_scale) * lr,
            }
        )
    return torch.optim.Adam(param_groups, weight_decay=weight_decay)


def seed_everything(seed=1234):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


# def compute_val_structure_metrics(outputs, data, config):
#     """
#     V2 METRIC CHANGE:
#     Compute validation metrics for:
#     1. roof vertex detection
#     2. foot vertex detection
#     3. roof contour edge detection
#     4. roof-foot side edge detection
#     """
#     roof_vertex_total = init_count_stats()
#     foot_vertex_total = init_count_stats()
#     roof_edge_total = init_count_stats()
#     rf_edge_total = init_count_stats()
#
#     roof_graph = outputs["roof_graph"].detach().cpu()
#     foot_graph = outputs["foot_graph"].detach().cpu()
#     roof_perm = outputs["roof_permutation"].detach().cpu()
#     rf_log_prob = outputs["rf_sinkhorn_log_prob"].detach().cpu()
#
#     roof_gt_perm_batch = torch.stack(data[3]).detach().cpu()
#     rf_gt_perm_dust_batch = torch.stack(data[13]).detach().cpu()
#
#     for b in range(roof_graph.shape[0]):
#         pred_roof_points = roof_graph[b].numpy()
#         pred_foot_points = foot_graph[b].numpy()
#         gt_roof_points = np.asarray(data[1][b], dtype=np.float32)
#         gt_foot_points = np.asarray(data[4][b], dtype=np.float32)
#
#         roof_vertex_stats = point_detection_stats(
#             pred_roof_points, gt_roof_points, config.metrics.vertex_match_thresh
#         )
#         foot_vertex_stats = point_detection_stats(
#             pred_foot_points, gt_foot_points, config.metrics.vertex_match_thresh
#         )
#         accumulate_stats(roof_vertex_total, roof_vertex_stats)
#         accumulate_stats(foot_vertex_total, foot_vertex_stats)
#
#         pred_roof_edges = permutation_to_undirected_edges(
#             roof_perm[b], pred_roof_points, threshold=config.metrics.roof_score_thresh
#         )
#         gt_roof_edges = permutation_to_undirected_edges(
#             roof_gt_perm_batch[b], gt_roof_points, threshold=0.5
#         )
#         roof_edge_stats = edge_detection_stats(
#             pred_roof_edges, gt_roof_edges, config.metrics.edge_match_thresh
#         )
#         accumulate_stats(roof_edge_total, roof_edge_stats)
#
#         pred_rf_edges = rf_logprob_to_side_edges(
#             rf_log_prob[b],
#             pred_roof_points,
#             pred_foot_points,
#             score_threshold=config.metrics.rf_score_thresh,
#         )
#         gt_rf_edges = rf_gt_matrix_to_side_edges(
#             rf_gt_perm_dust_batch[b], gt_roof_points, gt_foot_points
#         )
#         rf_edge_stats = edge_detection_stats(
#             pred_rf_edges, gt_rf_edges, config.metrics.edge_match_thresh
#         )
#         accumulate_stats(rf_edge_total, rf_edge_stats)
#
#     return {
#         "roof_vertex": roof_vertex_total,
#         "foot_vertex": foot_vertex_total,
#         "roof_edge": roof_edge_total,
#         "rf_edge": rf_edge_total,
#     }


if __name__ == "__main__":
    seed_everything(42)
    os.environ["NCCL_DEBUG"] = "WARN"
    os.environ["NCCL_BLOCKING_WAIT"] = "1"

    begin_time = time.time()
    currtime = time.strftime("%Y%m%d_%H%M%S", time.localtime())

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_file",
        type=str,
        default="training/configs/train_3d_polyworld_bonai.yaml",
    )
    parser.add_argument("--job_id", type=str, default="edgeaux")
    parser.add_argument("--job_name", type=str, default="3d_polyworld")
    args = parser.parse_args()

    with open(args.config_file, "r") as f:
        config = yaml.safe_load(f)
    config = Box(config)
    experiment_name = args.job_name + "_" + args.job_id

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    print(f"[Init] Global rank {rank}/{world_size}, Local rank {local_rank}, Device {device}")

    train_dataset = build_dataset_aug(**config.data.train)
    val_dataset = build_dataset_aug(**config.data.val)
    train_sample = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sample = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        sampler=train_sample,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        sampler=val_sample,
        collate_fn=collate_fn,
        drop_last=True,
    )

    model = ThreeDPolyWorld(config.model, device).to(device)
    if getattr(config.model, "load_pretrained", False):
        model.load_state_dict(
            torch.load(config.model.pretrained_model_path, map_location=device, weights_only=True),
            strict=False,
        )
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    model.train()

    log_path = os.path.join("./outputs/", experiment_name + "/logs/")
    writer = SummaryWriter(log_dir=log_path)
    checkpoint_path = "./outputs/" + experiment_name + "/checkpoints/"
    result_path = "./outputs/" + experiment_name + "/results/"
    os.makedirs(checkpoint_path, exist_ok=True)
    os.makedirs(result_path, exist_ok=True)

    foot_coord_lr_scale = getattr(config.train, "foot_coord_lr_scale", None)
    optimizer = get_param_groups_v2(
        model,
        config.train.lr,
        config.train.weight_decay,
        foot_coord_lr_scale=foot_coord_lr_scale,
    )
    lr_scheduler = ReduceLROnPlateau(optimizer, **config.train.lr_scheduler.params)

    # V2 CHANGE: use rank 0 for logging / checkpointing so single-GPU training also works.
    if dist.get_rank() == 0:
        print("--------------------------------------")
        print(f"Begin training at {currtime}")
        print(f"expriment_name : {experiment_name}")
        print(f"log_path : {log_path}")
        print("train size: ", len(train_dataset))
        print("val size: ", len(val_dataset))
        print("config:  ", config)
        if foot_coord_lr_scale is not None:
            foot_coord_trainable = sum(
                p.numel()
                for name, p in model.module.named_parameters()
                if "foot_coord_backbone" in name and p.requires_grad
            )
            print(
                "foot coord detector: trainable_params={} lr={:.8f}".format(
                    foot_coord_trainable,
                    float(config.train.lr) * float(foot_coord_lr_scale),
                )
            )
        print("--------------------------------------")

    epochs = config.train.epochs
    best_val_loss = 1e10
    roof_det_weight = float(getattr(config.train, "roof_det_loss_weight", 0))
    roof_match_weight = float(getattr(config.train, "roof_match_loss_weight", 0))
    foot_det_weight = float(getattr(config.train, "foot_det_loss_weight", 0.5))
    rf_match_weight = float(getattr(config.train, "rf_match_loss_weight", 1.0))
    edge_aux_cfg = getattr(config.train, "edge_aux", {})
    edge_aux_weight = float(getattr(edge_aux_cfg, "weight", 0.1))
    edge_aux_pos_weight = float(getattr(edge_aux_cfg, "pos_weight", 20.0))
    edge_aux_use_dust = bool(getattr(edge_aux_cfg, "use_dust", True))
    # ==================== V2 GENERALIZATION CHANGE: matching loss hyper-params ====================
    roof_match_neg_weight = float(getattr(config.train, "roof_match_neg_weight", 0.25))
    rf_match_neg_weight = float(getattr(config.train, "rf_match_neg_weight", 0.25))
    roof_match_neg_pos_ratio = float(getattr(config.train, "roof_match_neg_pos_ratio", 3.0))
    rf_match_neg_pos_ratio = float(getattr(config.train, "rf_match_neg_pos_ratio", 3.0))
    # Gradient clipping max norm (global norm). Set to 0 to disable.
    max_grad_norm = float(getattr(config.train, "max_grad_norm", 1.0))
    roof_det_loss_fn = MultiTaskDetLoss(
        mask_weight=float(getattr(config.train, "det_mask_weight", 1.0)),
        corner_weight=float(getattr(config.train, "det_corner_weight", 2.0)),
        gaussian_weight=float(getattr(config.train, "det_gaussian_weight", 2.0)),
    )
    foot_det_loss_fn = MultiTaskDetLoss(
        mask_weight=float(getattr(config.train, "det_mask_weight", 1.0)),
        corner_weight=float(getattr(config.train, "det_corner_weight", 2.0)),
        gaussian_weight=float(getattr(config.train, "det_gaussian_weight", 2.0)),
    )

    for epoch in range(epochs):
        train_sample.set_epoch(epoch)
        avg_train_loss = []
        avg_train_roof_det_loss = []
        avg_train_roof_match_loss = []
        avg_train_foot_det_loss = []
        avg_train_rf_match_loss = []
        avg_train_rf_edge_aux_loss = []
        avg_train_roof_match_pos_loss = []
        avg_train_roof_match_neg_loss = []
        avg_train_rf_match_pos_loss = []
        avg_train_rf_match_neg_loss = []

        for i, data in enumerate(train_dataloader):
            outputs = model(data)
            rr_gt_permutation = torch.stack(data[3]).to(device)
            rf_gt_permutation = torch.stack(data[13]).to(device)
            roof_det_batch = {
                "building_mask": torch.stack(data[7]).to(device),
                "corner_binary": torch.stack(data[15]).to(device),
                "corner_gaussian": torch.stack(data[17]).to(device),
            }
            foot_det_batch = {
                "building_mask": torch.stack(data[14]).to(device),
                "corner_binary": torch.stack(data[16]).to(device),
                "corner_gaussian": torch.stack(data[18]).to(device),
            }

            loss_roof_det, roof_det_loss_dict = roof_det_loss_fn(
                outputs["roof_det_outputs"], roof_det_batch
            )
            # ==================== V2 GENERALIZATION CHANGE: upgraded roof matching loss ====================
            # loss_roof_match, roof_match_loss_dict = compute_matching_loss_with_hard_negatives(
            #     outputs["roof_sinkhorn_log_prob"],
            #     rr_gt_permutation,
            #     neg_weight=roof_match_neg_weight,
            #     neg_pos_ratio=roof_match_neg_pos_ratio,
            # )
            loss_roof_match =  -torch.mean(torch.masked_select(outputs['roof_sinkhorn_log_prob'], rr_gt_permutation == 1))
            loss_rf_match =  -torch.mean(torch.masked_select(outputs['rf_sinkhorn_log_prob'], rf_gt_permutation == 1))
            loss_rf_edge_aux = compute_rf_edge_aux_loss(
                outputs.get("rf_edge_aux", None),
                rf_gt_permutation,
                pos_weight=edge_aux_pos_weight,
                use_dust=edge_aux_use_dust,
            )
            loss_foot_det, foot_det_loss_dict = foot_det_loss_fn(
                outputs["foot_det_outputs"], foot_det_batch
            )
            # ==================== V2 GENERALIZATION CHANGE: upgraded roof-foot matching loss ====================
            # loss_rf_match, rf_match_loss_dict = compute_matching_loss_with_hard_negatives(
            #     outputs["rf_sinkhorn_log_prob"],
            #     rf_gt_permutation,
            #     neg_weight=rf_match_neg_weight,
            #     neg_pos_ratio=rf_match_neg_pos_ratio,
            # )
            # rf_log_prob = outputs["rf_sinkhorn_log_prob"]
            # rf_pos_mask = rf_gt_permutation == 1
            # rf_selected = torch.masked_select(rf_log_prob, rf_pos_mask)
            # if dist.get_rank() == 0 and i % 1 == 0:
            #     print(
            #         "[RF_DEBUG]",
            #         "iter=", i,
            #         "pos_num=", int(rf_pos_mask.sum().item()),
            #         "selected_num=", rf_selected.numel(),
            #         "logprob_finite=", bool(torch.isfinite(rf_log_prob).all().item()),
            #         "selected_finite=", bool(torch.isfinite(rf_selected).all().item()) if rf_selected.numel() > 0 else "EMPTY",
            #         "logprob_min=", float(rf_log_prob[torch.isfinite(rf_log_prob)].min().item()) if torch.isfinite(rf_log_prob).any() else "NO_FINITE",
            #         "logprob_max=", float(rf_log_prob[torch.isfinite(rf_log_prob)].max().item()) if torch.isfinite(rf_log_prob).any() else "NO_FINITE",
            #     )
            loss = (
                roof_det_weight * loss_roof_det
                + roof_match_weight * loss_roof_match
                + foot_det_weight * loss_foot_det
                + rf_match_weight * loss_rf_match
                + edge_aux_weight * loss_rf_edge_aux
            )

            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping (global norm) disabled per request
            # if max_grad_norm > 0:
            #     total_norm = torch.nn.utils.clip_grad_norm_(
            #         [p for p in model.parameters() if p.requires_grad], max_grad_norm
            #     )
            #     if dist.get_rank() == 0 and i % 50 == 0:
            #         print(f"[grad_clip] iter={i} total_norm={total_norm:.4f} max_grad_norm={max_grad_norm}")
            optimizer.step()

            avg_train_loss.append(loss.item())
            avg_train_roof_det_loss.append(loss_roof_det.item())
            avg_train_roof_match_loss.append(loss_roof_match.item())
            avg_train_foot_det_loss.append(loss_foot_det.item())
            avg_train_rf_match_loss.append(loss_rf_match.item())
            avg_train_rf_edge_aux_loss.append(loss_rf_edge_aux.item())
            # avg_train_roof_match_pos_loss.append(roof_match_loss_dict["pos"].item())
            # avg_train_roof_match_neg_loss.append(roof_match_loss_dict["neg"].item())
            # avg_train_rf_match_pos_loss.append(rf_match_loss_dict["pos"].item())
            # avg_train_rf_match_neg_loss.append(rf_match_loss_dict["neg"].item())

            if dist.get_rank() == 0 and i % 5 == 0:
                print(
                    "Epoch: {} | Iteration: {} | Loss: {} | "
                    "Loss_roof_det: {} | Loss_roof_match: {} | "
                    "Loss_foot_det: {} | Loss_rf_match: {} | Loss_rf_edge_aux: {} | time: {}".format(
                        epoch,
                        i,
                        loss.item(),
                        loss_roof_det.item(),
                        loss_roof_match.item(),
                        loss_foot_det.item(),
                        loss_rf_match.item(),
                        loss_rf_edge_aux.item(),
                        time.strftime("%Y%m%d_%H%M%S", time.localtime()),
                    )
                )
                writer.add_scalar("each5iters/total", float(loss), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/roof_det", float(loss_roof_det), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/roof_match", float(loss_roof_match), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/foot_det", float(loss_foot_det), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/rf_match", float(loss_rf_match), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/rf_edge_aux", float(loss_rf_edge_aux), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/roof_det_mask", float(roof_det_loss_dict["mask"]), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/roof_det_corner", float(roof_det_loss_dict["corner"]), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/roof_det_gaussian", float(roof_det_loss_dict["gaussian"]), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/foot_det_mask", float(foot_det_loss_dict["mask"]), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/foot_det_corner", float(foot_det_loss_dict["corner"]), epoch * len(train_dataloader) + i)
                writer.add_scalar("each5iters/foot_det_gaussian", float(foot_det_loss_dict["gaussian"]), epoch * len(train_dataloader) + i)
                # ==================== V2 GENERALIZATION CHANGE: matching loss decomposition ====================
                # writer.add_scalar("each5iters/roof_match_pos", float(roof_match_loss_dict["pos"]), epoch * len(train_dataloader) + i)
                # writer.add_scalar("each5iters/roof_match_neg", float(roof_match_loss_dict["neg"]), epoch * len(train_dataloader) + i)
                # writer.add_scalar("each5iters/rf_match_pos", float(rf_match_loss_dict["pos"]), epoch * len(train_dataloader) + i)
                # writer.add_scalar("each5iters/rf_match_neg", float(rf_match_loss_dict["neg"]), epoch * len(train_dataloader) + i)

        avg_train_loss = np.mean(avg_train_loss)
        avg_train_roof_det_loss = np.mean(avg_train_roof_det_loss)
        avg_train_roof_match_loss = np.mean(avg_train_roof_match_loss)
        avg_train_foot_det_loss = np.mean(avg_train_foot_det_loss)
        avg_train_rf_match_loss = np.mean(avg_train_rf_match_loss)
        # Matching-loss decomposition is currently disabled, so keep these
        # sync/log fields as scalar zeros instead of empty Python lists.
        avg_train_roof_match_pos_loss = 0.0
        avg_train_roof_match_neg_loss = 0.0
        avg_train_rf_match_pos_loss = 0.0
        avg_train_rf_match_neg_loss = 0.0
        sync_tensor = sync_loss(
            [
                avg_train_loss,
                avg_train_roof_det_loss,
                avg_train_roof_match_loss,
                avg_train_foot_det_loss,
                avg_train_rf_match_loss,
                avg_train_roof_match_pos_loss,
                avg_train_roof_match_neg_loss,
                avg_train_rf_match_pos_loss,
                avg_train_rf_match_neg_loss,
            ],
            device,
        )
        avg_train_loss = sync_tensor[0].item()
        avg_train_roof_det_loss = sync_tensor[1].item()
        avg_train_roof_match_loss = sync_tensor[2].item()
        avg_train_foot_det_loss = sync_tensor[3].item()
        avg_train_rf_match_loss = sync_tensor[4].item()
        avg_train_roof_match_pos_loss = sync_tensor[5].item()
        avg_train_roof_match_neg_loss = sync_tensor[6].item()
        avg_train_rf_match_pos_loss = sync_tensor[7].item()
        avg_train_rf_match_neg_loss = sync_tensor[8].item()

        if dist.get_rank() == 0:
            print(
                "[Train] Epoch {} | total {:.6f} | roof_det {:.6f} | roof_match {:.6f} "
                "(pos {:.6f} / neg {:.6f}) | foot_det {:.6f} | rf {:.6f} "
                "(pos {:.6f} / neg {:.6f})".format(
                    epoch,
                    avg_train_loss,
                    avg_train_roof_det_loss,
                    avg_train_roof_match_loss,
                    avg_train_roof_match_pos_loss,
                    avg_train_roof_match_neg_loss,
                    avg_train_foot_det_loss,
                    avg_train_rf_match_loss,
                    avg_train_rf_match_pos_loss,
                    avg_train_rf_match_neg_loss,
                )
            )
            writer.add_scalar("epoch/train_total", avg_train_loss, epoch)
            writer.add_scalar("epoch/train_roof_det", avg_train_roof_det_loss, epoch)
            writer.add_scalar("epoch/train_roof_match", avg_train_roof_match_loss, epoch)
            writer.add_scalar("epoch/train_foot_det", avg_train_foot_det_loss, epoch)
            writer.add_scalar("epoch/train_rf", avg_train_rf_match_loss, epoch)
            writer.add_scalar("epoch/train_roof_match_pos", avg_train_roof_match_pos_loss, epoch)
            writer.add_scalar("epoch/train_roof_match_neg", avg_train_roof_match_neg_loss, epoch)
            writer.add_scalar("epoch/train_rf_match_pos", avg_train_rf_match_pos_loss, epoch)
            writer.add_scalar("epoch/train_rf_match_neg", avg_train_rf_match_neg_loss, epoch)

        model.eval()
        avg_val_loss = []
        avg_val_roof_det_loss = []
        avg_val_roof_match_loss = []
        avg_val_foot_det_loss = []
        avg_val_rf_match_loss = []
        avg_val_roof_match_pos_loss = []
        avg_val_roof_match_neg_loss = []
        avg_val_rf_match_pos_loss = []
        avg_val_rf_match_neg_loss = []
        # Structural metric computation is temporarily disabled because it is the
        # main validation bottleneck: it decodes points/edges and runs matching
        # for every sample on CPU after each validation forward pass.
        with torch.no_grad():
            for data in val_dataloader:
                outputs = model(data)
                rr_gt_permutation = torch.stack(data[3]).to(device)
                rf_gt_permutation = torch.stack(data[13]).to(device)
                roof_det_batch = {
                    "building_mask": torch.stack(data[7]).to(device),
                    "corner_binary": torch.stack(data[15]).to(device),
                    "corner_gaussian": torch.stack(data[17]).to(device),
                }
                foot_det_batch = {
                    "building_mask": torch.stack(data[14]).to(device),
                    "corner_binary": torch.stack(data[16]).to(device),
                    "corner_gaussian": torch.stack(data[18]).to(device),
                }

                loss_roof_det, _ = roof_det_loss_fn(outputs["roof_det_outputs"], roof_det_batch)
                loss_roof_match =  -torch.mean(torch.masked_select(outputs['roof_sinkhorn_log_prob'], rr_gt_permutation == 1))
                loss_rf_match =  -torch.mean(torch.masked_select(outputs['rf_sinkhorn_log_prob'], rf_gt_permutation == 1))
                loss_foot_det, _ = foot_det_loss_fn(outputs["foot_det_outputs"], foot_det_batch)
                
                loss = (
                    roof_det_weight * loss_roof_det
                    + roof_match_weight * loss_roof_match
                    + foot_det_weight * loss_foot_det
                    + rf_match_weight * loss_rf_match
                )

                avg_val_loss.append(loss.item())
                avg_val_roof_det_loss.append(loss_roof_det.item())
                avg_val_roof_match_loss.append(loss_roof_match.item())
                avg_val_foot_det_loss.append(loss_foot_det.item())
                avg_val_rf_match_loss.append(loss_rf_match.item())
                # avg_val_roof_match_pos_loss.append(roof_match_loss_dict["pos"].item())
                # avg_val_roof_match_neg_loss.append(roof_match_loss_dict["neg"].item())
                # avg_val_rf_match_pos_loss.append(rf_match_loss_dict["pos"].item())
                # avg_val_rf_match_neg_loss.append(rf_match_loss_dict["neg"].item())

                # batch_metrics = compute_val_structure_metrics(outputs, data, config)
                # accumulate_stats(roof_vertex_stats_total, batch_metrics["roof_vertex"])
                # accumulate_stats(foot_vertex_stats_total, batch_metrics["foot_vertex"])
                # accumulate_stats(roof_edge_stats_total, batch_metrics["roof_edge"])
                # accumulate_stats(rf_edge_stats_total, batch_metrics["rf_edge"])

        model.train()
        avg_val_loss = np.mean(avg_val_loss)
        avg_val_roof_det_loss = np.mean(avg_val_roof_det_loss)
        avg_val_roof_match_loss = np.mean(avg_val_roof_match_loss)
        avg_val_foot_det_loss = np.mean(avg_val_foot_det_loss)
        avg_val_rf_match_loss = np.mean(avg_val_rf_match_loss)
        avg_val_roof_match_pos_loss = 0.0
        avg_val_roof_match_neg_loss = 0.0
        avg_val_rf_match_pos_loss = 0.0
        avg_val_rf_match_neg_loss = 0.0
        sync_tensor = sync_loss(
            [
                avg_val_loss,
                avg_val_roof_det_loss,
                avg_val_roof_match_loss,
                avg_val_foot_det_loss,
                avg_val_rf_match_loss,
                avg_val_roof_match_pos_loss,
                avg_val_roof_match_neg_loss,
                avg_val_rf_match_pos_loss,
                avg_val_rf_match_neg_loss,
            ],
            device,
        )
        avg_val_loss = sync_tensor[0].item()
        avg_val_roof_det_loss = sync_tensor[1].item()
        avg_val_roof_match_loss = sync_tensor[2].item()
        avg_val_foot_det_loss = sync_tensor[3].item()
        avg_val_rf_match_loss = sync_tensor[4].item()
        avg_val_roof_match_pos_loss = sync_tensor[5].item()
        avg_val_roof_match_neg_loss = sync_tensor[6].item()
        avg_val_rf_match_pos_loss = sync_tensor[7].item()
        avg_val_rf_match_neg_loss = sync_tensor[8].item()

        lr_scheduler.step(avg_val_loss)

        if dist.get_rank() == 0:
            print(
                "[Val] Epoch {} | total {:.6f} | roof_det {:.6f} | roof_match {:.6f} "
                "(pos {:.6f} / neg {:.6f}) | foot_det {:.6f} | rf {:.6f} "
                "(pos {:.6f} / neg {:.6f})".format(
                    epoch,
                    avg_val_loss,
                    avg_val_roof_det_loss,
                    avg_val_roof_match_loss,
                    avg_val_roof_match_pos_loss,
                    avg_val_roof_match_neg_loss,
                    avg_val_foot_det_loss,
                    avg_val_rf_match_loss,
                    avg_val_rf_match_pos_loss,
                    avg_val_rf_match_neg_loss,
                )
            )
            writer.add_scalar("epoch/val_total", avg_val_loss, epoch)
            writer.add_scalar("epoch/val_roof_det", avg_val_roof_det_loss, epoch)
            writer.add_scalar("epoch/val_roof_match", avg_val_roof_match_loss, epoch)
            writer.add_scalar("epoch/val_foot_det", avg_val_foot_det_loss, epoch)
            writer.add_scalar("epoch/val_rf", avg_val_rf_match_loss, epoch)
            writer.add_scalar("epoch/val_roof_match_pos", avg_val_roof_match_pos_loss, epoch)
            writer.add_scalar("epoch/val_roof_match_neg", avg_val_roof_match_neg_loss, epoch)
            writer.add_scalar("epoch/val_rf_match_pos", avg_val_rf_match_pos_loss, epoch)
            writer.add_scalar("epoch/val_rf_match_neg", avg_val_rf_match_neg_loss, epoch)

        if avg_val_loss < best_val_loss and dist.get_rank() == 0:
            best_val_loss = avg_val_loss
            save_checkpoint(epoch, model, optimizer, os.path.join(checkpoint_path, "best_val_loss.pth"))

        if dist.get_rank() == 0:
            save_checkpoint(epoch, model, optimizer, os.path.join(checkpoint_path, "latest.pth"))

    if dist.get_rank() == 0:
        total_time = time.time() - begin_time
        print(f"Training finished in {total_time / 3600:.2f} hours")
