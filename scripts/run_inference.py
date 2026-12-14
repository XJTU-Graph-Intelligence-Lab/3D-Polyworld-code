#!/usr/bin/env python3
"""Inference-only demo for the 3D-PolyWorld BONAI roof-foot matcher.

The script loads a small COCO-style sample set, runs the released prediction
model, writes a compact JSON graph representation, and saves simple
visualizations. It intentionally does not include any training logic.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from box import Box
from torch.utils.data import DataLoader


RELEASE_ROOT = Path(__file__).resolve().parents[1]
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from data.building_graph_dataset import build_building_graph_dataset, collate_fn
from metrics.building_graph_metrics import (
    _infer_foot_edge_indices,
    collect_ground_truth,
    collect_prediction,
    evaluate_one_sample,
)
from models.three_d_polyworld import ThreeDPolyWorld


def _to_builtin(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().tolist()
    if isinstance(value, dict):
        return {key: _to_builtin(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def _load_config(path: Path) -> Box:
    with path.open("r") as f:
        config = Box(yaml.safe_load(f))
    return config


def _build_dataset(config: Box):
    data_cfg = config.data.val
    return build_building_graph_dataset(
        annotation_name=data_cfg.annotation_name,
        img_size=data_cfg.img_size,
        cache_path=data_cfg.cache_path,
        max_corner_points=data_cfg.max_corner_points,
        dilation_kernel=data_cfg.dilation_kernel,
        gaussian_sigma=getattr(data_cfg, "gaussian_sigma", 3.0),
        transform=False,
        exclude=data_cfg.exclude,
        shuffle=False,
    )


def _remap_checkpoint_keys(state_dict: dict) -> dict:
    prefix_map = {
        "rf_gnn.rf_block.": "side_graph_transformer.cross_layer_block.",
        "rf_gnn.": "side_graph_transformer.",
        "side_graph_transformer.rf_block.": "side_graph_transformer.cross_layer_block.",
        "rf_edge_score_head.": "side_edge_score_head.",
        "roof_prior.gnn.": "roof_prior.gnn.",
    }
    remapped = {}
    for key, val in state_dict.items():
        new_key = key
        for old_prefix, new_prefix in prefix_map.items():
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix):]
                break
        remapped[new_key] = val
    return remapped


def _load_model(config: Box, checkpoint: Path, device: torch.device) -> ThreeDPolyWorld:
    model = ThreeDPolyWorld(config.model, device).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    state_dict = state.get("model_state_dict", state) if isinstance(state, dict) else state
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {key.replace("module.", "", 1): val for key, val in state_dict.items()}
    state_dict = _remap_checkpoint_keys(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        f"[run_inference] loaded checkpoint: {checkpoint}\n"
        f"  missing keys: {len(missing)}, unexpected keys: {len(unexpected)}"
    )
    model.eval()
    return model


def _edge_indices_to_points(points: np.ndarray, edges: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(edges) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)
    return np.stack([points[edges[:, 0]], points[edges[:, 1]]], axis=1)


def _draw_graph(image_path: Path, pred: dict, output_path: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return

    roof_points = np.asarray(pred["roof_points"], dtype=np.float32).reshape(-1, 2)
    foot_points = np.asarray(pred["foot_points"], dtype=np.float32).reshape(-1, 2)
    roof_edges = np.asarray(pred["roof_edges"], dtype=np.float32).reshape(-1, 2, 2)
    side_edges = np.asarray(pred["side_edges"], dtype=np.float32).reshape(-1, 2, 2)
    foot_edges = np.asarray(pred["foot_edges"], dtype=np.float32).reshape(-1, 2, 2)

    def draw_edges(edges, color, thickness=2):
        for edge in edges:
            y1, x1 = edge[0]
            y2, x2 = edge[1]
            cv2.line(
                image,
                (int(round(x1)), int(round(y1))),
                (int(round(x2)), int(round(y2))),
                color,
                thickness,
                lineType=cv2.LINE_AA,
            )

    draw_edges(foot_edges, (255, 160, 0), 2)
    draw_edges(side_edges, (0, 220, 255), 2)
    draw_edges(roof_edges, (0, 255, 0), 2)

    for y, x in roof_points:
        cv2.circle(image, (int(round(x)), int(round(y))), 2, (0, 255, 0), -1)
    for y, x in foot_points:
        cv2.circle(image, (int(round(x)), int(round(y))), 2, (255, 160, 0), -1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def _summarize_metrics(all_metrics):
    totals = {
        "roof_vertex": {"tp": 0, "fp": 0, "fn": 0},
        "roof_edge": {"tp": 0, "fp": 0, "fn": 0},
        "side_edge": {"tp": 0, "fp": 0, "fn": 0},
    }
    for item in all_metrics:
        for group in totals:
            for key in totals[group]:
                totals[group][key] += int(item[group][key])

    summary = {}
    for group, counts in totals.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        summary[group] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            **counts,
        }
    return summary


def run(args):
    os.chdir(RELEASE_ROOT)
    config = _load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset = _build_dataset(config)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    model = _load_model(config, args.checkpoint, device)

    predictions = []
    sample_metrics = []
    image_dir = RELEASE_ROOT / "sample_data" / "512images"
    vis_dir = args.vis_dir
    vis_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for sample_idx, data in enumerate(loader):
            if args.num_samples > 0 and sample_idx >= args.num_samples:
                break
            outputs = model(data) if args.use_gt_aligned_candidates else model.predict(data)
            pred = collect_prediction(outputs, config)
            foot_edge_indices = _infer_foot_edge_indices(
                pred["roof_edge_indices"], pred["side_pairs"]
            )
            foot_edges = _edge_indices_to_points(pred["foot_points"], foot_edge_indices)
            pred["foot_edge_indices"] = foot_edge_indices
            pred["foot_edges"] = foot_edges

            meta = data[19][0] if len(data) > 19 else {}
            file_name = meta.get("file_name", f"sample_{sample_idx:04d}.png")
            record = {
                "sample_index": sample_idx,
                "image_id": int(meta.get("image_id", sample_idx)),
                "file_name": file_name,
                "roof_points": pred["roof_points"],
                "foot_points": pred["foot_points"],
                "roof_edge_indices": pred["roof_edge_indices"],
                "side_pairs": pred["side_pairs"],
                "foot_edge_indices": foot_edge_indices,
                "roof_edges": pred["roof_edges"],
                "side_edges": pred["side_edges"],
                "foot_edges": foot_edges,
            }
            predictions.append(_to_builtin(record))

            gt = collect_ground_truth(data)
            metrics = evaluate_one_sample(
                pred,
                gt,
                vertex_threshold=args.vertex_threshold,
                edge_threshold=args.edge_threshold,
            )
            sample_metrics.append(metrics)
            _draw_graph(image_dir / file_name, record, vis_dir / f"{sample_idx:04d}_{file_name}")
            print(
                f"[{sample_idx + 1}/{len(dataset)}] {file_name}: "
                f"roof_edges={len(record['roof_edge_indices'])}, "
                f"side_edges={len(record['side_pairs'])}, "
                f"foot_edges={len(record['foot_edge_indices'])}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "use_gt_aligned_candidates": bool(args.use_gt_aligned_candidates),
        "num_samples": len(predictions),
        "metrics_summary": _to_builtin(_summarize_metrics(sample_metrics)),
        "predictions": predictions,
    }
    with args.output.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"[run_inference] wrote {args.output}")
    print(f"[run_inference] wrote visualizations to {vis_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=RELEASE_ROOT / "configs" / "inference_3d_polyworld.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=RELEASE_ROOT / "checkpoints" / "3d_polyworld.pth",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--vertex_threshold", type=float, default=20.0)
    parser.add_argument("--edge_threshold", type=float, default=20.0)
    parser.add_argument(
        "--use_gt_aligned_candidates",
        action="store_true",
        help="Use the forward path with GT-aligned candidates. Default uses model.predict().",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RELEASE_ROOT / "outputs" / "demo_predictions.json",
    )
    parser.add_argument(
        "--vis_dir",
        type=Path,
        default=RELEASE_ROOT / "outputs" / "vis",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
