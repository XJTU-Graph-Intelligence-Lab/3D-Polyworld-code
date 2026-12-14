import argparse
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml
from box import Box
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from data.roof_vertex_dataset import (
    build_det_dataset_v2,
    build_train_transform,
    build_val_transform,
)
from models.backbone.sam_backbone_det_v2 import SAMBackboneDetV2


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


def collate_fn(batch):
    images = torch.stack([item["image"] for item in batch], dim=0)
    building_mask = torch.stack([item["building_mask"] for item in batch], dim=0)
    corner_binary = torch.stack([item["corner_binary"] for item in batch], dim=0)
    corner_gaussian = torch.stack([item["corner_gaussian"] for item in batch], dim=0)
    roof_vertices = [item["roof_vertices"] for item in batch]
    image_ids = torch.stack([item["image_id"] for item in batch], dim=0)
    return {
        "image": images,
        "building_mask": building_mask,
        "corner_binary": corner_binary,
        "corner_gaussian": corner_gaussian,
        "roof_vertices": roof_vertices,
        "image_id": image_ids,
    }


def get_param_groups(model, lr, weight_decay):
    encoder_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "image_encoder" in name:
            encoder_params.append(param)
        else:
            other_params.append(param)

    return Adam(
        [
            {"params": encoder_params, "lr": lr * 0.2},
            {"params": other_params, "lr": lr},
        ],
        weight_decay=weight_decay,
    )


@torch.no_grad()
def compute_mask_metrics(logits, targets, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - intersection
    iou = ((intersection + 1e-6) / (union + 1e-6)).mean().item()
    dice = (
        (2 * intersection + 1e-6)
        / (preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6)
    ).mean().item()
    return iou, dice


@torch.no_grad()
def extract_peak_points(heatmap, threshold=0.35, topk=512, kernel=3):
    pooled = torch.nn.functional.max_pool2d(
        heatmap, kernel_size=kernel, stride=1, padding=kernel // 2
    )
    keep = (heatmap == pooled) & (heatmap > threshold)
    points = []
    for b in range(heatmap.shape[0]):
        ys, xs = torch.where(keep[b, 0])
        scores = heatmap[b, 0, ys, xs]
        if len(scores) > topk:
            top_scores, top_idx = torch.topk(scores, topk)
            ys = ys[top_idx]
            xs = xs[top_idx]
        points.append(torch.stack([ys, xs], dim=1).cpu().numpy())
    return points


@torch.no_grad()
def compute_vertex_metrics(pred_points_batch, gt_points_batch, radius=5.0):
    matched_pred = 0
    total_pred = 0
    total_gt = 0

    for pred_points, gt_points in zip(pred_points_batch, gt_points_batch):
        pred_points = np.asarray(pred_points, dtype=np.float32)
        gt_points = np.asarray(gt_points, dtype=np.float32)
        total_pred += len(pred_points)
        total_gt += len(gt_points)

        if len(pred_points) == 0 or len(gt_points) == 0:
            continue

        used_gt = set()
        for pred in pred_points:
            distances = np.linalg.norm(gt_points - pred[None, :], axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] <= radius and nearest not in used_gt:
                matched_pred += 1
                used_gt.add(nearest)

    precision = matched_pred / max(total_pred, 1)
    recall = matched_pred / max(total_gt, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return precision, recall, f1


@torch.no_grad()
def compute_dataset_vertex_metrics(
    dataloader,
    model,
    device,
    peak_threshold=0.35,
    match_radius=10.0,
    log_heatmap_stats=False,
):
    """
    Compute whole-dataset vertex precision / recall / F1.

    Args:
        dataloader: validation or test DataLoader
        model: detection model
        device: torch device
        peak_threshold: threshold used to extract peak points from gaussian head
        match_radius: distance threshold (in pixels) for pred/gt matching

    Returns:
        dict with dataset-level precision, recall, f1 and point counts.
    """
    model.eval()
    all_pred_points = []
    all_gt_points = []
    heatmap_max_values = []
    heatmap_mean_values = []

    for batch in dataloader:
        images = batch["image"].to(device)
        _, outputs = model(images)
        heatmaps = torch.sigmoid(outputs["corner_gaussian_logit"])
        if log_heatmap_stats:
            heatmap_max_values.append(float(heatmaps.max().detach().cpu()))
            heatmap_mean_values.append(float(heatmaps.mean().detach().cpu()))
        pred_points = extract_peak_points(heatmaps, threshold=peak_threshold)
        all_pred_points.extend(pred_points)
        all_gt_points.extend(batch["roof_vertices"])

    precision, recall, f1 = compute_vertex_metrics(
        all_pred_points, all_gt_points, radius=match_radius
    )
    total_pred_points = int(sum(len(points) for points in all_pred_points))
    total_gt_points = int(sum(len(points) for points in all_gt_points))
    total_matched_points = int(round(precision * max(total_pred_points, 1)))
    heatmap_max = float(np.max(heatmap_max_values)) if heatmap_max_values else 0.0
    heatmap_mean = float(np.mean(heatmap_mean_values)) if heatmap_mean_values else 0.0

    model.train()
    return {
        "vertex_precision": precision,
        "vertex_recall": recall,
        "vertex_f1": f1,
        "vertex_total_pred_points": total_pred_points,
        "vertex_total_gt_points": total_gt_points,
        "vertex_total_matched_points": total_matched_points,
        "vertex_peak_threshold": peak_threshold,
        "vertex_match_radius": match_radius,
        "heatmap_max": heatmap_max,
        "heatmap_mean": heatmap_mean,
    }


@torch.no_grad()
def evaluate_det_v2(
    dataloader,
    model,
    loss_fn,
    device,
    peak_threshold=0.35,
    match_radius=10.0,
    log_heatmap_stats=False,
):
    model.eval()
    losses = []
    mask_ious = []
    mask_dices = []

    for batch in dataloader:
        images = batch["image"].to(device)
        batch["building_mask"] = batch["building_mask"].to(device)
        batch["corner_binary"] = batch["corner_binary"].to(device)
        batch["corner_gaussian"] = batch["corner_gaussian"].to(device)

        _, outputs = model(images)
        total_loss, _ = loss_fn(outputs, batch)
        losses.append(total_loss.item())

        iou, dice = compute_mask_metrics(
            outputs["building_mask_logit"], batch["building_mask"].unsqueeze(1)
        )
        mask_ious.append(iou)
        mask_dices.append(dice)

    vertex_metrics = compute_dataset_vertex_metrics(
        dataloader=dataloader,
        model=model,
        device=device,
        peak_threshold=peak_threshold,
        match_radius=match_radius,
        log_heatmap_stats=log_heatmap_stats,
    )
    metrics = {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "mask_iou": float(np.mean(mask_ious)) if mask_ious else 0.0,
        "mask_dice": float(np.mean(mask_dices)) if mask_dices else 0.0,
        "vertex_precision": vertex_metrics["vertex_precision"],
        "vertex_recall": vertex_metrics["vertex_recall"],
        "vertex_f1": vertex_metrics["vertex_f1"],
        "heatmap_max": vertex_metrics["heatmap_max"],
        "heatmap_mean": vertex_metrics["heatmap_mean"],
    }
    model.train()
    return metrics


def save_checkpoint(epoch, model, optimizer, save_path):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(checkpoint, save_path)


if __name__ == "__main__":
    begin_time = time.time()
    currtime = time.strftime("%Y%m%d_%H%M%S", time.localtime())

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default="training/configs/train_roof_vertex_detector_bonai.yaml")
    parser.add_argument("--job_id", type=str, default="detv2")
    args = parser.parse_args()

    with open(args.config_file, "r") as f:
        config = Box(yaml.safe_load(f))

    experiment_name = currtime + "_" + config.experiment_name + "_" + args.job_id
    log_path = os.path.join("./outputs/logs/", experiment_name)
    writer = SummaryWriter(log_dir=log_path)

    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    model = SAMBackboneDetV2(config.model.backbone).to(device)
    pretrained_path = getattr(config.model.backbone, "pretrained_model_path", None)
    if pretrained_path:
        model.load_pretrained(
            pretrained_path,
            device=device,
            freeze_encoder=getattr(config.model.backbone, "freeze_encoder", False),
        )
    elif dist.get_rank() == 0:
        print("[main_det_v2] No pretrained_model_path is set; training from scratch.")

    model = DDP(model, device_ids=[rank])
    model = model.train()

    train_transform = build_train_transform() if config.data.transform else build_val_transform()
    val_transform = build_val_transform()

    train_dataset = build_det_dataset_v2(
        annotation_name=config.data.train_data,
        cache_path=config.data.cache_path,
        dataset_type=config.data.type,
        transform=train_transform,
        exclude=getattr(config.data, "exclude_train", None),
        gaussian_sigma=getattr(config.data, "gaussian_sigma", 3.0),
    )
    val_dataset = build_det_dataset_v2(
        annotation_name=config.data.val_data,
        cache_path=config.data.cache_path,
        dataset_type=config.data.type,
        transform=val_transform,
        exclude=getattr(config.data, "exclude_val", None),
        gaussian_sigma=getattr(config.data, "gaussian_sigma", 3.0),
    )

    sample_train = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True
    )
    sample_val = DistributedSampler(val_dataset, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        sampler=sample_train,
        collate_fn=collate_fn,
        drop_last=False,
        num_workers=getattr(config.data, "num_workers", 4),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        sampler=sample_val,
        collate_fn=collate_fn,
        drop_last=False,
        num_workers=getattr(config.data, "num_workers", 4),
        pin_memory=True,
    )

    if dist.get_rank() == 0:
        print("--------------------------------------")
        print(f"Begin training at {currtime}")
        print(f"expriment_name : {experiment_name}")
        print(f"log_path : {log_path}")
        print("train size: ", len(train_dataset))
        print("val size: ", len(val_dataset))
        print("config:  ", config)
        print("--------------------------------------")

    os.makedirs("./outputs/checkpoints/" + experiment_name, exist_ok=True)
    os.makedirs("./outputs/results/" + experiment_name, exist_ok=True)

    optimizer = get_param_groups(
        model, lr=config.train.lr, weight_decay=config.train.weight_decay
    )
    lr_scheduler = ReduceLROnPlateau(optimizer, **config.train.lr_scheduler.params)
    loss_fn = MultiTaskDetLoss(
        mask_weight=getattr(config.train.loss, "mask_weight", 1.0),
        corner_weight=getattr(config.train.loss, "corner_weight", 2.0),
        gaussian_weight=getattr(config.train.loss, "gaussian_weight", 2.0),
    )

    epochs = config.train.epochs
    best_val_f1 = -1.0
    epochs_no_improve = 0

    for epoch in range(epochs):
        sample_train.set_epoch(epoch)
        train_losses = []
        train_mask_losses = []
        train_corner_losses = []
        train_gaussian_losses = []

        for i, batch in enumerate(train_loader):
            images = batch["image"].to(device)
            batch["building_mask"] = batch["building_mask"].to(device)
            batch["corner_binary"] = batch["corner_binary"].to(device)
            batch["corner_gaussian"] = batch["corner_gaussian"].to(device)

            _, outputs = model(images)
            total_loss, loss_dict = loss_fn(outputs, batch)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            train_losses.append(total_loss.item())
            train_mask_losses.append(loss_dict["mask"].item())
            train_corner_losses.append(loss_dict["corner"].item())
            train_gaussian_losses.append(loss_dict["gaussian"].item())

            if dist.get_rank() == 0 and i % 10 == 0:
                print(
                    f"Epoch: {epoch} | Iteration: {i} | "
                    f"Loss: {total_loss.item():.4f} | "
                    f"Mask: {loss_dict['mask'].item():.4f} | "
                    f"Corner: {loss_dict['corner'].item():.4f} | "
                    f"Gaussian: {loss_dict['gaussian'].item():.4f}"
                )

        avg_train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        lr_scheduler.step(avg_train_loss)
        val_metrics = evaluate_det_v2(
            val_loader,
            model.module,
            loss_fn,
            device,
            peak_threshold=float(getattr(config.train, "peak_threshold", 0.1)),
            match_radius=float(getattr(config.train, "match_radius", 10.0)),
            log_heatmap_stats=bool(getattr(config.train, "log_heatmap_stats", True)),
        )

        if dist.get_rank() == 0:
            writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
            writer.add_scalar("train_loss", avg_train_loss, epoch)
            writer.add_scalar("train_mask_loss", np.mean(train_mask_losses), epoch)
            writer.add_scalar("train_corner_loss", np.mean(train_corner_losses), epoch)
            writer.add_scalar(
                "train_gaussian_loss", np.mean(train_gaussian_losses), epoch
            )
            for key, value in val_metrics.items():
                writer.add_scalar(key, value, epoch)

            print(f"[INFO] EPOCH: {epoch + 1}/{config.train.epochs}")
            print(f"Train loss: {avg_train_loss:.6f}")
            print(f"Val metrics: {val_metrics}")

        current_score = val_metrics["vertex_f1"]
        if dist.get_rank() == 0 and current_score > best_val_f1:
            best_val_f1 = current_score
            epochs_no_improve = 0
            print("Got a new best val vertex F1. Saving model ...")
            torch.save(
                model.module.state_dict(),
                "./outputs/checkpoints/" + experiment_name + "/best_val_vertex_f1.pth",
            )
        else:
            epochs_no_improve += 1

        if dist.get_rank() == 0 and epoch % 5 == 0:
            save_checkpoint(
                epoch,
                model,
                optimizer,
                "./outputs/checkpoints/"
                + experiment_name
                + f"/checkpoint_epoch_{epoch}.pth",
            )

        if dist.get_rank() == 0 and epochs_no_improve >= config.train.early_stop:
            print("Early stopping")
            break

    writer.close()
    end_time = time.time()
    if dist.get_rank() == 0:
        print("Total time: {:.2f} minutes".format((end_time - begin_time) / 60))
