import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import cv2
import torch
import yaml
from box import Box
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _to_numpy(value, dtype=np.float32):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(value, dtype=dtype)


def _empty_stats():
    return {"tp": 0, "fp": 0, "fn": 0}


def _add_stats(total, part):
    for key in ("tp", "fp", "fn"):
        total[key] += int(part[key])


def _counts_to_prf(stats):
    tp = int(stats["tp"])
    fp = int(stats["fp"])
    fn = int(stats["fn"])
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _maximum_threshold_matches(distance_matrix, threshold):
    """Return the maximum number of one-to-one pairs inside a threshold."""
    if distance_matrix.size == 0:
        return 0
    can_match = distance_matrix <= float(threshold)
    if not np.any(can_match):
        return 0
    matching = maximum_bipartite_matching(
        csr_matrix(can_match), perm_type="column"
    )
    return int(np.count_nonzero(matching >= 0))


def _detection_stats(distance_matrix, num_pred, num_gt, threshold):
    if num_pred == 0 or num_gt == 0:
        tp = 0
    else:
        tp = _maximum_threshold_matches(distance_matrix, threshold)
    return {"tp": tp, "fp": int(num_pred - tp), "fn": int(num_gt - tp)}


def _point_stats(pred_points, gt_points, threshold):
    pred_points = np.asarray(pred_points, dtype=np.float32).reshape(-1, 2)
    gt_points = np.asarray(gt_points, dtype=np.float32).reshape(-1, 2)
    if len(pred_points) == 0 or len(gt_points) == 0:
        distances = np.empty((len(pred_points), len(gt_points)), dtype=np.float32)
    else:
        distances = np.linalg.norm(
            pred_points[:, None, :] - gt_points[None, :, :], axis=-1
        )
    return _detection_stats(
        distances, len(pred_points), len(gt_points), threshold
    )


def _undirected_edge_stats(pred_edges, gt_edges, threshold):
    pred_edges = np.asarray(pred_edges, dtype=np.float32).reshape(-1, 2, 2)
    gt_edges = np.asarray(gt_edges, dtype=np.float32).reshape(-1, 2, 2)
    if len(pred_edges) == 0 or len(gt_edges) == 0:
        distances = np.empty((len(pred_edges), len(gt_edges)), dtype=np.float32)
    else:
        forward = (
            np.linalg.norm(pred_edges[:, None, 0] - gt_edges[None, :, 0], axis=-1)
            + np.linalg.norm(pred_edges[:, None, 1] - gt_edges[None, :, 1], axis=-1)
        )
        reverse = (
            np.linalg.norm(pred_edges[:, None, 0] - gt_edges[None, :, 1], axis=-1)
            + np.linalg.norm(pred_edges[:, None, 1] - gt_edges[None, :, 0], axis=-1)
        )
        distances = 0.5 * np.minimum(forward, reverse)
    return _detection_stats(distances, len(pred_edges), len(gt_edges), threshold)


def _edge_match_count(pred_edges, gt_edges, threshold):
    pred_edges = np.asarray(pred_edges, dtype=np.float32).reshape(-1, 2, 2)
    gt_edges = np.asarray(gt_edges, dtype=np.float32).reshape(-1, 2, 2)
    if len(pred_edges) == 0 or len(gt_edges) == 0:
        return 0
    forward = (
        np.linalg.norm(pred_edges[:, None, 0] - gt_edges[None, :, 0], axis=-1)
        + np.linalg.norm(pred_edges[:, None, 1] - gt_edges[None, :, 1], axis=-1)
    )
    reverse = (
        np.linalg.norm(pred_edges[:, None, 0] - gt_edges[None, :, 1], axis=-1)
        + np.linalg.norm(pred_edges[:, None, 1] - gt_edges[None, :, 0], axis=-1)
    )
    distances = 0.5 * np.minimum(forward, reverse)
    return _maximum_threshold_matches(distances, threshold)


def _permutation_to_edges(permutation, points, threshold=0.5, valid_mask=None):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    permutation = _to_numpy(permutation)
    num_points = min(len(points), permutation.shape[0], permutation.shape[1])
    adjacency = permutation[:num_points, :num_points] > float(threshold)
    adjacency = adjacency | adjacency.T
    np.fill_diagonal(adjacency, False)

    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)[:num_points]
        adjacency &= valid_mask[:, None] & valid_mask[None, :]

    rows, cols = np.where(np.triu(adjacency, k=1))
    if len(rows) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)
    return np.stack((points[rows], points[cols]), axis=1)


def _predicted_side_edges(
    permutation,
    roof_points,
    foot_points,
    roof_valid_mask,
    foot_valid_mask,
    score_threshold,
):
    permutation = _to_numpy(permutation, dtype=np.float64)
    roof_points = np.asarray(roof_points, dtype=np.float32).reshape(-1, 2)
    foot_points = np.asarray(foot_points, dtype=np.float32).reshape(-1, 2)
    num_roof = min(len(roof_points), permutation.shape[0])
    num_foot = min(len(foot_points), permutation.shape[1])
    roof_valid_mask = np.asarray(roof_valid_mask, dtype=bool)[:num_roof]
    foot_valid_mask = np.asarray(foot_valid_mask, dtype=bool)[:num_foot]

    # Use the model's decoded rf_permutation directly. Re-running Hungarian on
    # rf_sinkhorn_log_prob can produce a different side-edge set from the model
    # forward path because the model also applies mutual-match filtering.
    real_perm = permutation[:num_roof, :num_foot]
    row_indices, col_indices = np.where(real_perm > float(score_threshold))
    keep = (
        roof_valid_mask[row_indices]
        & foot_valid_mask[col_indices]
    )
    row_indices = row_indices[keep]
    col_indices = col_indices[keep]
    if len(row_indices) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)
    return np.stack((roof_points[row_indices], foot_points[col_indices]), axis=1)


def _predicted_side_pairs(
    permutation,
    roof_valid_mask,
    foot_valid_mask,
    score_threshold,
):
    permutation = _to_numpy(permutation, dtype=np.float64)
    roof_valid_mask = np.asarray(roof_valid_mask, dtype=bool).reshape(-1)
    foot_valid_mask = np.asarray(foot_valid_mask, dtype=bool).reshape(-1)
    num_roof = min(len(roof_valid_mask), permutation.shape[0])
    num_foot = min(len(foot_valid_mask), permutation.shape[1])
    roof_valid_mask = roof_valid_mask[:num_roof]
    foot_valid_mask = foot_valid_mask[:num_foot]
    roof_compact = np.full(num_roof, -1, dtype=np.int64)
    foot_compact = np.full(num_foot, -1, dtype=np.int64)
    roof_compact[np.where(roof_valid_mask)[0]] = np.arange(int(roof_valid_mask.sum()))
    foot_compact[np.where(foot_valid_mask)[0]] = np.arange(int(foot_valid_mask.sum()))

    rows, cols = np.where(permutation[:num_roof, :num_foot] > float(score_threshold))
    keep = roof_valid_mask[rows] & foot_valid_mask[cols]
    if not np.any(keep):
        return np.empty((0, 2), dtype=np.int64)
    rows = roof_compact[rows[keep]]
    cols = foot_compact[cols[keep]]
    valid = (rows >= 0) & (cols >= 0)
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack([rows[valid], cols[valid]]).astype(np.int64)


def _gt_side_edges(gt_matrix, roof_points, foot_points):
    gt_matrix = _to_numpy(gt_matrix)
    roof_points = np.asarray(roof_points, dtype=np.float32).reshape(-1, 2)
    foot_points = np.asarray(foot_points, dtype=np.float32).reshape(-1, 2)
    num_roof = min(len(roof_points), gt_matrix.shape[0] - 1)
    num_foot = min(len(foot_points), gt_matrix.shape[1] - 1)
    rows, cols = np.where(gt_matrix[:num_roof, :num_foot] > 0.5)
    if len(rows) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)
    return np.stack((roof_points[rows], foot_points[cols]), axis=1)


def _polygon_to_edges(points):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) < 2:
        return np.empty((0, 2, 2), dtype=np.float32)
    return np.stack((points, np.roll(points, -1, axis=0)), axis=1)


def _polygon_mask(points, height, width):
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) < 3:
        return mask
    pts = np.rint(points).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, int(width) - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, int(height) - 1)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def _mask_iou(mask_a, mask_b):
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter / union) if union > 0 else 0.0


def _edges_to_polygon(edges):
    edges = np.asarray(edges, dtype=np.float32).reshape(-1, 2, 2)
    if len(edges) == 0:
        return np.empty((0, 2), dtype=np.float32)
    points = np.unique(edges.reshape(-1, 2), axis=0).astype(np.float32)
    if len(points) < 3:
        return np.empty((0, 2), dtype=np.float32)

    adjacency = {idx: [] for idx in range(len(points))}
    for edge in edges:
        ids = []
        for endpoint in edge:
            distances = np.linalg.norm(points - endpoint.reshape(1, 2), axis=1)
            ids.append(int(distances.argmin()))
        if ids[0] != ids[1]:
            adjacency[ids[0]].append(ids[1])
            adjacency[ids[1]].append(ids[0])

    start = int(np.lexsort((points[:, 1], points[:, 0]))[0])
    ordered = [start]
    prev = -1
    cur = start
    for _ in range(len(points) + 2):
        candidates = [idx for idx in adjacency[cur] if idx != prev]
        if not candidates:
            break
        nxt = candidates[0]
        if nxt == start:
            break
        ordered.append(nxt)
        prev, cur = cur, nxt
    if len(ordered) >= 3:
        return points[np.asarray(ordered, dtype=np.int64)]

    hull = cv2.convexHull(points.reshape(-1, 1, 2)).reshape(-1, 2)
    return hull.astype(np.float32)


def _building_polygon(building, key_prefix):
    polygon_key = f"{key_prefix}_polygon"
    edge_key = f"{key_prefix}_edges"
    point_key = f"{key_prefix}_points"
    if polygon_key in building:
        points = np.asarray(building[polygon_key], dtype=np.float32).reshape(-1, 2)
        if len(points) >= 3:
            return points
    if edge_key in building:
        points = _edges_to_polygon(building[edge_key])
        if len(points) >= 3:
            return points
    if point_key in building:
        points = np.asarray(building[point_key], dtype=np.float32).reshape(-1, 2)
        if len(points) >= 3:
            hull = cv2.convexHull(points.reshape(-1, 1, 2)).reshape(-1, 2)
            return hull.astype(np.float32)
    return np.empty((0, 2), dtype=np.float32)


def _polygon_iou(poly_a, poly_b, height, width):
    return _mask_iou(
        _polygon_mask(poly_a, height, width),
        _polygon_mask(poly_b, height, width),
    )


def _edge_indices_to_points(points, edge_indices):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    edge_indices = np.asarray(edge_indices, dtype=np.int64).reshape(-1, 2)
    if len(edge_indices) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)
    return np.stack((points[edge_indices[:, 0]], points[edge_indices[:, 1]]), axis=1)


def _side_pairs_to_edges(roof_points, foot_points, side_pairs):
    roof_points = np.asarray(roof_points, dtype=np.float32).reshape(-1, 2)
    foot_points = np.asarray(foot_points, dtype=np.float32).reshape(-1, 2)
    side_pairs = np.asarray(side_pairs, dtype=np.int64).reshape(-1, 2)
    if len(side_pairs) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)
    return np.stack((roof_points[side_pairs[:, 0]], foot_points[side_pairs[:, 1]]), axis=1)


def _filter_side_pairs_by_connected_roof(side_pairs, roof_edge_indices):
    side_pairs = np.asarray(side_pairs, dtype=np.int64).reshape(-1, 2)
    roof_edge_indices = np.asarray(roof_edge_indices, dtype=np.int64).reshape(-1, 2)
    if len(side_pairs) == 0 or len(roof_edge_indices) == 0:
        return np.empty((0, 2), dtype=np.int64)
    connected_roof_indices = np.unique(roof_edge_indices.reshape(-1))
    keep = np.isin(side_pairs[:, 0], connected_roof_indices)
    return side_pairs[keep].astype(np.int64).reshape(-1, 2)


def _infer_foot_edge_indices(roof_edge_indices, side_pairs):
    roof_edge_indices = np.asarray(roof_edge_indices, dtype=np.int64).reshape(-1, 2)
    side_pairs = np.asarray(side_pairs, dtype=np.int64).reshape(-1, 2)
    if len(roof_edge_indices) == 0 or len(side_pairs) == 0:
        return np.empty((0, 2), dtype=np.int64)
    roof_to_foot = {}
    for roof_index, foot_index in side_pairs:
        roof_to_foot.setdefault(int(roof_index), int(foot_index))
    inferred = []
    for left, right in roof_edge_indices:
        left = int(left)
        right = int(right)
        if left not in roof_to_foot or right not in roof_to_foot:
            continue
        foot_left = roof_to_foot[left]
        foot_right = roof_to_foot[right]
        if foot_left == foot_right:
            continue
        inferred.append([foot_left, foot_right])
    if not inferred:
        return np.empty((0, 2), dtype=np.int64)
    inferred = np.sort(np.asarray(inferred, dtype=np.int64), axis=1)
    inferred = np.unique(inferred, axis=0)
    return inferred


def _connected_components(num_vertices, edge_indices):
    edge_indices = np.asarray(edge_indices, dtype=np.int64).reshape(-1, 2)
    adjacency = [[] for _ in range(int(num_vertices))]
    for left, right in edge_indices:
        left = int(left)
        right = int(right)
        if left < 0 or right < 0 or left >= num_vertices or right >= num_vertices:
            continue
        adjacency[left].append(right)
        adjacency[right].append(left)

    visited = np.zeros(num_vertices, dtype=bool)
    components = []
    for start in range(num_vertices):
        if visited[start] or len(adjacency[start]) == 0:
            continue
        stack = [start]
        visited[start] = True
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for nxt in adjacency[node]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        components.append(np.asarray(component, dtype=np.int64))
    return components


def _predicted_buildings(prediction):
    roof_points = np.asarray(prediction["roof_points"], dtype=np.float32).reshape(-1, 2)
    foot_points = np.asarray(prediction["foot_points"], dtype=np.float32).reshape(-1, 2)
    roof_edge_indices = np.asarray(prediction["roof_edge_indices"], dtype=np.int64).reshape(-1, 2)
    side_pairs = np.asarray(prediction["side_pairs"], dtype=np.int64).reshape(-1, 2)
    buildings = []
    for component in _connected_components(len(roof_points), roof_edge_indices):
        component_set = set(component.tolist())
        component_edges = np.asarray(
            [
                edge for edge in roof_edge_indices
                if int(edge[0]) in component_set and int(edge[1]) in component_set
            ],
            dtype=np.int64,
        ).reshape(-1, 2)
        component_side_pairs = np.asarray(
            [pair for pair in side_pairs if int(pair[0]) in component_set],
            dtype=np.int64,
        ).reshape(-1, 2)
        component_foot_edges = _infer_foot_edge_indices(component_edges, component_side_pairs)
        buildings.append(
            {
                "roof_points": roof_points[component],
                "foot_points": foot_points,
                "roof_edge_indices": component_edges,
                "side_pairs": component_side_pairs,
                "foot_edge_indices": component_foot_edges,
                "roof_edges": _edge_indices_to_points(roof_points, component_edges),
                "side_edges": _side_pairs_to_edges(roof_points, foot_points, component_side_pairs),
                "foot_edges": _edge_indices_to_points(foot_points, component_foot_edges),
                "roof_centroid": roof_points[component].mean(axis=0) if len(component) else np.zeros(2, dtype=np.float32),
            }
        )
    return buildings


def _gt_buildings(data):
    if len(data) <= 19 or not isinstance(data[19][0], dict):
        return []
    meta = data[19][0]
    instances = meta.get("instances", [])
    buildings = []
    for instance in instances:
        roof_polygon = np.asarray(instance["roof_polygon"], dtype=np.float32).reshape(-1, 2)
        foot_polygon = np.asarray(instance["foot_polygon"], dtype=np.float32).reshape(-1, 2)
        if len(roof_polygon) < 3 or len(foot_polygon) < 3:
            continue
        side_count = min(len(roof_polygon), len(foot_polygon))
        side_pairs = np.column_stack([np.arange(side_count), np.arange(side_count)]).astype(np.int64)
        buildings.append(
            {
                "roof_points": roof_polygon,
                "foot_points": foot_polygon,
                "roof_polygon": roof_polygon,
                "foot_polygon": foot_polygon,
                "roof_edges": _polygon_to_edges(roof_polygon),
                "foot_edges": _polygon_to_edges(foot_polygon),
                "side_edges": _side_pairs_to_edges(roof_polygon, foot_polygon, side_pairs),
                "roof_centroid": np.asarray(instance["roof_centroid"], dtype=np.float32).reshape(2),
            }
        )
    return buildings


def _match_buildings(pred_buildings, gt_buildings, distance_threshold):
    if len(pred_buildings) == 0 or len(gt_buildings) == 0:
        return [], list(range(len(pred_buildings))), list(range(len(gt_buildings)))
    pred_centroids = np.asarray([b["roof_centroid"] for b in pred_buildings], dtype=np.float32)
    gt_centroids = np.asarray([b["roof_centroid"] for b in gt_buildings], dtype=np.float32)
    distances = np.linalg.norm(pred_centroids[:, None, :] - gt_centroids[None, :, :], axis=-1)
    row_ind, col_ind = linear_sum_assignment(distances)
    matches = []
    used_pred = set()
    used_gt = set()
    for pred_idx, gt_idx in zip(row_ind.tolist(), col_ind.tolist()):
        if distances[pred_idx, gt_idx] <= float(distance_threshold):
            matches.append((pred_idx, gt_idx))
            used_pred.add(pred_idx)
            used_gt.add(gt_idx)
    unmatched_pred = [idx for idx in range(len(pred_buildings)) if idx not in used_pred]
    unmatched_gt = [idx for idx in range(len(gt_buildings)) if idx not in used_gt]
    return matches, unmatched_pred, unmatched_gt


def _evaluate_building_completeness(prediction, data, edge_threshold, complete_threshold, match_threshold):
    pred_buildings = _predicted_buildings(prediction)
    gt_buildings = _gt_buildings(data)
    if len(gt_buildings) == 0:
        return None

    matches, unmatched_pred, unmatched_gt = _match_buildings(
        pred_buildings,
        gt_buildings,
        distance_threshold=match_threshold,
    )

    complete = {"tp": 0, "fp": 0, "fn": 0}
    edge_totals = {
        "roof_tp": 0,
        "roof_total": 0,
        "side_tp": 0,
        "side_total": 0,
        "foot_tp": 0,
        "foot_total": 0,
    }
    completeness_scores = []

    for pred_idx, gt_idx in matches:
        pred_building = pred_buildings[pred_idx]
        gt_building = gt_buildings[gt_idx]
        roof_tp = _edge_match_count(pred_building["roof_edges"], gt_building["roof_edges"], edge_threshold)
        side_tp = _edge_match_count(pred_building["side_edges"], gt_building["side_edges"], edge_threshold)
        foot_tp = _edge_match_count(pred_building["foot_edges"], gt_building["foot_edges"], edge_threshold)
        roof_total = len(gt_building["roof_edges"])
        side_total = len(gt_building["side_edges"])
        foot_total = len(gt_building["foot_edges"])
        total_gt_edges = roof_total + side_total + foot_total
        completeness = (roof_tp + side_tp + foot_tp) / max(total_gt_edges, 1)
        completeness_scores.append(float(completeness))

        edge_totals["roof_tp"] += int(roof_tp)
        edge_totals["roof_total"] += int(roof_total)
        edge_totals["side_tp"] += int(side_tp)
        edge_totals["side_total"] += int(side_total)
        edge_totals["foot_tp"] += int(foot_tp)
        edge_totals["foot_total"] += int(foot_total)

        if completeness >= float(complete_threshold):
            complete["tp"] += 1
        else:
            complete["fp"] += 1
            complete["fn"] += 1

    complete["fp"] += int(len(unmatched_pred))
    complete["fn"] += int(len(unmatched_gt))
    completeness_scores.extend([0.0] * len(unmatched_gt))

    gt_count = len(gt_buildings)
    pred_count = len(pred_buildings)
    return {
        "complete": complete,
        "mean_edge_completeness": float(np.mean(completeness_scores)) if completeness_scores else 0.0,
        "matched_buildings": int(len(matches)),
        "gt_buildings": int(gt_count),
        "pred_buildings": int(pred_count),
        "roof_edge_recall": float(edge_totals["roof_tp"] / max(edge_totals["roof_total"], 1)),
        "side_edge_recall": float(edge_totals["side_tp"] / max(edge_totals["side_total"], 1)),
        "foot_edge_recall": float(edge_totals["foot_tp"] / max(edge_totals["foot_total"], 1)),
    }


def _greedy_roof_iou_match(pred_buildings, gt_buildings, height, width):
    candidates = []
    for pred_idx, pred_building in enumerate(pred_buildings):
        pred_roof = _building_polygon(pred_building, "roof")
        if len(pred_roof) < 3:
            continue
        for gt_idx, gt_building in enumerate(gt_buildings):
            gt_roof = _building_polygon(gt_building, "roof")
            if len(gt_roof) < 3:
                continue
            roof_iou = _polygon_iou(pred_roof, gt_roof, height, width)
            candidates.append((roof_iou, pred_idx, gt_idx))
    candidates.sort(reverse=True, key=lambda item: item[0])

    matched_pred = set()
    matched_gt = set()
    matches = []
    for roof_iou, pred_idx, gt_idx in candidates:
        if pred_idx in matched_pred or gt_idx in matched_gt:
            continue
        matched_pred.add(pred_idx)
        matched_gt.add(gt_idx)
        matches.append((pred_idx, gt_idx, roof_iou))
    unmatched_pred = [idx for idx in range(len(pred_buildings)) if idx not in matched_pred]
    unmatched_gt = [idx for idx in range(len(gt_buildings)) if idx not in matched_gt]
    return matches, unmatched_pred, unmatched_gt


def _evaluate_roof_iou(prediction, data, height, width, iou_threshold):
    pred_buildings = _predicted_buildings(prediction)
    gt_buildings = _gt_buildings(data)
    if len(gt_buildings) == 0:
        return None
    matches, unmatched_pred, unmatched_gt = _greedy_roof_iou_match(
        pred_buildings, gt_buildings, height, width
    )
    stats = _empty_stats()
    ious = []
    for _, _, roof_iou in matches:
        ious.append(float(roof_iou))
        if roof_iou >= float(iou_threshold):
            stats["tp"] += 1
        else:
            stats["fp"] += 1
            stats["fn"] += 1
    stats["fp"] += len(unmatched_pred)
    stats["fn"] += len(unmatched_gt)
    return {
        "stats": stats,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "matched_count": int(len(matches)),
    }


def _evaluate_building_completeness_iou(
    prediction,
    data,
    height,
    width,
    complete_iou_threshold,
):
    pred_buildings = _predicted_buildings(prediction)
    gt_buildings = _gt_buildings(data)
    if len(gt_buildings) == 0:
        return None
    matches, unmatched_pred, unmatched_gt = _greedy_roof_iou_match(
        pred_buildings, gt_buildings, height, width
    )
    stats = _empty_stats()
    roof_ious = []
    foot_ious = []
    complete_ious = []
    for pred_idx, gt_idx, roof_iou in matches:
        pred_foot = _building_polygon(pred_buildings[pred_idx], "foot")
        gt_foot = _building_polygon(gt_buildings[gt_idx], "foot")
        foot_iou = _polygon_iou(pred_foot, gt_foot, height, width) if len(pred_foot) >= 3 and len(gt_foot) >= 3 else 0.0
        complete_iou = min(float(roof_iou), float(foot_iou))
        roof_ious.append(float(roof_iou))
        foot_ious.append(float(foot_iou))
        complete_ious.append(float(complete_iou))
        if complete_iou >= float(complete_iou_threshold):
            stats["tp"] += 1
        else:
            stats["fp"] += 1
            stats["fn"] += 1
    stats["fp"] += len(unmatched_pred)
    stats["fn"] += len(unmatched_gt)
    complete_ious.extend([0.0] * len(unmatched_gt))
    return {
        "stats": stats,
        "mean_roof_iou": float(np.mean(roof_ious)) if roof_ious else 0.0,
        "mean_foot_iou": float(np.mean(foot_ious)) if foot_ious else 0.0,
        "mean_complete_iou": float(np.mean(complete_ious)) if complete_ious else 0.0,
        "matched_count": int(len(matches)),
    }


def _collect_iou_match_scores(prediction, data, height, width):
    pred_buildings = _predicted_buildings(prediction)
    gt_buildings = _gt_buildings(data)
    if len(gt_buildings) == 0:
        return None
    matches, _, _ = _greedy_roof_iou_match(
        pred_buildings, gt_buildings, height, width
    )
    roof_ious = []
    foot_ious = []
    complete_ious = []
    for pred_idx, gt_idx, roof_iou in matches:
        pred_foot = _building_polygon(pred_buildings[pred_idx], "foot")
        gt_foot = _building_polygon(gt_buildings[gt_idx], "foot")
        foot_iou = (
            _polygon_iou(pred_foot, gt_foot, height, width)
            if len(pred_foot) >= 3 and len(gt_foot) >= 3
            else 0.0
        )
        complete_iou = min(float(roof_iou), float(foot_iou))
        roof_ious.append(float(roof_iou))
        foot_ious.append(float(foot_iou))
        complete_ious.append(float(complete_iou))
    return {
        "roof_ious": roof_ious,
        "foot_ious": foot_ious,
        "complete_ious": complete_ious,
        "num_pred": int(len(pred_buildings)),
        "num_gt": int(len(gt_buildings)),
        "matched_count": int(len(matches)),
    }


def _stats_from_matched_iou_scores(scores, num_pred, num_gt, threshold):
    scores = [float(score) for score in scores]
    tp = sum(score >= float(threshold) for score in scores)
    failed_matches = len(scores) - tp
    unmatched_pred = int(num_pred) - len(scores)
    unmatched_gt = int(num_gt) - len(scores)
    return {
        "tp": int(tp),
        "fp": int(unmatched_pred + failed_matches),
        "fn": int(unmatched_gt + failed_matches),
    }


def _default_iou_thresholds():
    return [round(0.50 + 0.05 * idx, 2) for idx in range(9)]


def collect_prediction(outputs, config):
    metrics_cfg = getattr(config, "metrics", Box({}))
    roof_score_threshold = float(getattr(metrics_cfg, "roof_score_thresh", 0.5))
    rf_score_threshold = float(getattr(metrics_cfg, "rf_score_thresh", 0.0))

    roof_points = _to_numpy(outputs["roof_graph"][0])
    foot_points = _to_numpy(outputs["foot_graph"][0])
    roof_valid = _to_numpy(outputs["roof_valid_mask"][0], dtype=bool)
    foot_valid = _to_numpy(outputs["foot_valid_mask"][0], dtype=bool)
    compact_roof_points = roof_points[roof_valid]
    compact_foot_points = foot_points[foot_valid]
    roof_edges = _permutation_to_edges(
        outputs["roof_permutation"][0],
        roof_points,
        threshold=roof_score_threshold,
        valid_mask=roof_valid,
    )
    roof_valid_indices = np.flatnonzero(roof_valid)
    roof_compact_map = {int(full_idx): compact_idx for compact_idx, full_idx in enumerate(roof_valid_indices.tolist())}
    roof_edge_indices = []
    for edge in roof_edges:
        left_candidates = np.where(np.all(np.isclose(compact_roof_points, edge[0], atol=1e-4), axis=1))[0]
        right_candidates = np.where(np.all(np.isclose(compact_roof_points, edge[1], atol=1e-4), axis=1))[0]
        if len(left_candidates) and len(right_candidates):
            roof_edge_indices.append([int(left_candidates[0]), int(right_candidates[0])])
    side_pairs = _predicted_side_pairs(
        outputs["rf_permutation"][0],
        roof_valid,
        foot_valid,
        rf_score_threshold,
    )
    roof_edge_indices = np.asarray(roof_edge_indices, dtype=np.int64).reshape(-1, 2)
    side_pairs = _filter_side_pairs_by_connected_roof(side_pairs, roof_edge_indices)
    return {
        "roof_points": compact_roof_points,
        "foot_points": compact_foot_points,
        "roof_edges": roof_edges,
        "roof_edge_indices": roof_edge_indices,
        "side_pairs": side_pairs,
        "side_edges": _side_pairs_to_edges(compact_roof_points, compact_foot_points, side_pairs),
    }


def collect_ground_truth(data):
    roof_points = np.asarray(data[1][0], dtype=np.float32).reshape(-1, 2)
    foot_points = np.asarray(data[4][0], dtype=np.float32).reshape(-1, 2)
    roof_permutation = torch.stack(data[3])[0]
    rf_permutation = torch.stack(data[13])[0]
    return {
        "roof_points": roof_points,
        "roof_edges": _permutation_to_edges(
            roof_permutation, roof_points, threshold=0.5
        ),
        "side_edges": _gt_side_edges(rf_permutation, roof_points, foot_points),
    }


def evaluate_one_sample(pred, gt, vertex_threshold, edge_threshold):
    return {
        "roof_vertex": _point_stats(
            pred["roof_points"], gt["roof_points"], vertex_threshold
        ),
        "roof_edge": _undirected_edge_stats(
            pred["roof_edges"], gt["roof_edges"], edge_threshold
        ),
        "side_edge": _undirected_edge_stats(
            pred["side_edges"], gt["side_edges"], edge_threshold
        ),
    }


def _load_dataset_builder(version):
    if version != "3d_polyworld":
        raise NotImplementedError(version)

    from data.building_graph_dataset import build_building_graph_dataset, collate_fn

    return build_building_graph_dataset, collate_fn


def _load_model_class(version):
    if version != "3d_polyworld":
        raise NotImplementedError(version)

    from models.three_d_polyworld import ThreeDPolyWorld

    return ThreeDPolyWorld


def build_dataset(config, split, version):
    data_cfg = config.data.train if split == "train" else config.data.val
    builder, collate_fn = _load_dataset_builder(version)
    dataset = builder(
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
    return dataset, collate_fn


def load_model(config, checkpoint_path, version, device):
    model = _load_model_class(version)(config.model, device).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {key.replace("module.", "", 1): value for key, value in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        f"[building_graph_metrics] loaded checkpoint: {checkpoint_path}\n"
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )
    model.eval()
    return model


def evaluate_model(args):
    with open(args.config_file, "r") as config_file:
        config = Box(yaml.safe_load(config_file))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset, collate_fn = build_dataset(config, args.split, args.version)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = load_model(config, args.checkpoint, args.version, device)

    total = {
        "roof_vertex": _empty_stats(),
        "roof_edge": _empty_stats(),
        "side_edge": _empty_stats(),
    }
    building_complete_total = _empty_stats()
    building_complete_scores = []
    building_metric_count = 0
    building_recall_sums = {"roof": 0.0, "side": 0.0, "foot": 0.0}
    roof_iou_total = _empty_stats()
    roof_iou_scores = []
    roof_iou_metric_count = 0
    building_complete_iou_total = _empty_stats()
    building_complete_iou_scores = []
    building_complete_iou_roof_scores = []
    building_complete_iou_foot_scores = []
    building_complete_iou_metric_count = 0
    iou_thresholds = _default_iou_thresholds()
    roof_iou_sweep = {threshold: _empty_stats() for threshold in iou_thresholds}
    building_complete_iou_sweep = {
        threshold: _empty_stats() for threshold in iou_thresholds
    }
    iou_sweep_metric_count = 0
    roof_iou_sweep_scores = []
    building_complete_iou_sweep_scores = []
    building_complete_iou_sweep_roof_scores = []
    building_complete_iou_sweep_foot_scores = []
    evaluated = 0
    inference_seconds = 0.0
    metric_seconds = 0.0

    with torch.inference_mode():
        for data_index, data in enumerate(dataloader):
            if data_index < args.start_index:
                continue
            if args.num_samples > 0 and evaluated >= args.num_samples:
                break

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            # outputs = model.predict(data)
            # outputs = model.dual_score_predict(data)
            outputs = model(data)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - start

            start = time.perf_counter()
            prediction = collect_prediction(outputs, config)
            metrics = evaluate_one_sample(
                prediction,
                collect_ground_truth(data),
                vertex_threshold=args.vertex_threshold,
                edge_threshold=args.edge_threshold,
            )
            metric_seconds += time.perf_counter() - start
            for group in total:
                _add_stats(total[group], metrics[group])
            building_metrics = _evaluate_building_completeness(
                prediction,
                data,
                edge_threshold=args.edge_threshold,
                complete_threshold=args.building_complete_thresh,
                match_threshold=args.building_match_threshold,
            )
            if building_metrics is not None:
                _add_stats(building_complete_total, building_metrics["complete"])
                building_complete_scores.append(float(building_metrics["mean_edge_completeness"]))
                building_recall_sums["roof"] += float(building_metrics["roof_edge_recall"])
                building_recall_sums["side"] += float(building_metrics["side_edge_recall"])
                building_recall_sums["foot"] += float(building_metrics["foot_edge_recall"])
                building_metric_count += 1

            image_h = int(args.image_height)
            image_w = int(args.image_width)
            roof_iou_metrics = _evaluate_roof_iou(
                prediction,
                data,
                image_h,
                image_w,
                iou_threshold=args.roof_iou_threshold,
            )
            if roof_iou_metrics is not None:
                _add_stats(roof_iou_total, roof_iou_metrics["stats"])
                roof_iou_scores.append(float(roof_iou_metrics["mean_iou"]))
                roof_iou_metric_count += 1

            building_iou_metrics = _evaluate_building_completeness_iou(
                prediction,
                data,
                image_h,
                image_w,
                complete_iou_threshold=args.building_complete_iou_thresh,
            )
            if building_iou_metrics is not None:
                _add_stats(building_complete_iou_total, building_iou_metrics["stats"])
                building_complete_iou_scores.append(float(building_iou_metrics["mean_complete_iou"]))
                building_complete_iou_roof_scores.append(float(building_iou_metrics["mean_roof_iou"]))
                building_complete_iou_foot_scores.append(float(building_iou_metrics["mean_foot_iou"]))
                building_complete_iou_metric_count += 1

            iou_match_scores = _collect_iou_match_scores(
                prediction,
                data,
                image_h,
                image_w,
            )
            if iou_match_scores is not None:
                for threshold in iou_thresholds:
                    _add_stats(
                        roof_iou_sweep[threshold],
                        _stats_from_matched_iou_scores(
                            iou_match_scores["roof_ious"],
                            iou_match_scores["num_pred"],
                            iou_match_scores["num_gt"],
                            threshold,
                        ),
                    )
                    _add_stats(
                        building_complete_iou_sweep[threshold],
                        _stats_from_matched_iou_scores(
                            iou_match_scores["complete_ious"],
                            iou_match_scores["num_pred"],
                            iou_match_scores["num_gt"],
                            threshold,
                        ),
                    )
                roof_iou_sweep_scores.append(
                    float(np.mean(iou_match_scores["roof_ious"]))
                    if iou_match_scores["roof_ious"]
                    else 0.0
                )
                building_complete_iou_sweep_roof_scores.append(
                    float(np.mean(iou_match_scores["roof_ious"]))
                    if iou_match_scores["roof_ious"]
                    else 0.0
                )
                building_complete_iou_sweep_foot_scores.append(
                    float(np.mean(iou_match_scores["foot_ious"]))
                    if iou_match_scores["foot_ious"]
                    else 0.0
                )
                complete_ious_for_mean = list(iou_match_scores["complete_ious"])
                complete_ious_for_mean.extend(
                    [0.0]
                    * max(
                        int(iou_match_scores["num_gt"])
                        - int(iou_match_scores["matched_count"]),
                        0,
                    )
                )
                building_complete_iou_sweep_scores.append(
                    float(np.mean(complete_ious_for_mean))
                    if complete_ious_for_mean
                    else 0.0
                )
                iou_sweep_metric_count += 1
            evaluated += 1

            if evaluated % args.print_every == 0:
                print(f"[v2_predict_metrics] evaluated {evaluated} samples")

    summary = {
        "num_samples": evaluated,
        "roof_vertex": _counts_to_prf(total["roof_vertex"]),
        "roof_edge": _counts_to_prf(total["roof_edge"]),
        "side_edge": _counts_to_prf(total["side_edge"]),
        "timing_seconds": {
            "model_inference": float(inference_seconds),
            "metric_computation": float(metric_seconds),
            "metric_per_sample": float(metric_seconds / max(evaluated, 1)),
        },
    }
    if building_metric_count > 0:
        summary["building_complete"] = _counts_to_prf(building_complete_total)
        summary["building_complete"]["complete_threshold"] = float(args.building_complete_thresh)
        summary["building_complete"]["match_threshold"] = float(args.building_match_threshold)
        summary["building_complete"]["mean_edge_completeness"] = float(
            np.mean(building_complete_scores)
        )
        summary["building_complete"]["mean_roof_edge_recall"] = float(
            building_recall_sums["roof"] / max(building_metric_count, 1)
        )
        summary["building_complete"]["mean_side_edge_recall"] = float(
            building_recall_sums["side"] / max(building_metric_count, 1)
        )
        summary["building_complete"]["mean_foot_edge_recall"] = float(
            building_recall_sums["foot"] / max(building_metric_count, 1)
        )
    if roof_iou_metric_count > 0:
        summary["roof_iou"] = _counts_to_prf(roof_iou_total)
        summary["roof_iou"]["iou_threshold"] = float(args.roof_iou_threshold)
        summary["roof_iou"]["mean_iou"] = float(np.mean(roof_iou_scores))

    if building_complete_iou_metric_count > 0:
        summary["building_complete_iou"] = _counts_to_prf(building_complete_iou_total)
        summary["building_complete_iou"]["complete_iou_threshold"] = float(
            args.building_complete_iou_thresh
        )
        summary["building_complete_iou"]["match_rule"] = "greedy_max_roof_iou"
        summary["building_complete_iou"]["score_rule"] = "min(roof_polygon_iou, foot_polygon_iou)"
        summary["building_complete_iou"]["mean_roof_iou"] = float(
            np.mean(building_complete_iou_roof_scores)
        )
        summary["building_complete_iou"]["mean_foot_iou"] = float(
            np.mean(building_complete_iou_foot_scores)
        )
        summary["building_complete_iou"]["mean_complete_iou"] = float(
            np.mean(building_complete_iou_scores)
        )
    if iou_sweep_metric_count > 0:
        summary["roof_iou_sweep"] = {}
        summary["building_complete_iou_sweep"] = {}
        mean_roof_iou = float(np.mean(roof_iou_sweep_scores))
        mean_complete_roof_iou = float(
            np.mean(building_complete_iou_sweep_roof_scores)
        )
        mean_complete_foot_iou = float(
            np.mean(building_complete_iou_sweep_foot_scores)
        )
        mean_complete_iou = float(np.mean(building_complete_iou_sweep_scores))
        for threshold in iou_thresholds:
            threshold_key = f"{threshold:.2f}"
            summary["roof_iou_sweep"][threshold_key] = _counts_to_prf(
                roof_iou_sweep[threshold]
            )
            summary["roof_iou_sweep"][threshold_key]["iou_threshold"] = float(
                threshold
            )
            summary["roof_iou_sweep"][threshold_key]["mean_iou"] = mean_roof_iou

            summary["building_complete_iou_sweep"][threshold_key] = _counts_to_prf(
                building_complete_iou_sweep[threshold]
            )
            summary["building_complete_iou_sweep"][threshold_key][
                "complete_iou_threshold"
            ] = float(threshold)
            summary["building_complete_iou_sweep"][threshold_key][
                "match_rule"
            ] = "greedy_max_roof_iou"
            summary["building_complete_iou_sweep"][threshold_key][
                "score_rule"
            ] = "min(roof_polygon_iou, foot_polygon_iou)"
            summary["building_complete_iou_sweep"][threshold_key][
                "mean_roof_iou"
            ] = mean_complete_roof_iou
            summary["building_complete_iou_sweep"][threshold_key][
                "mean_foot_iou"
            ] = mean_complete_foot_iou
            summary["building_complete_iou_sweep"][threshold_key][
                "mean_complete_iou"
            ] = mean_complete_iou
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if iou_sweep_metric_count > 0:
        print("[building_graph_metrics] IoU threshold sweep")
        print(
            "threshold | roof_p roof_r roof_f1 | "
            "complete_p complete_r complete_f1"
        )
        for threshold in iou_thresholds:
            threshold_key = f"{threshold:.2f}"
            roof_metrics = summary["roof_iou_sweep"][threshold_key]
            complete_metrics = summary["building_complete_iou_sweep"][threshold_key]
            print(
                f"{threshold_key} | "
                f"{roof_metrics['precision']:.4f} "
                f"{roof_metrics['recall']:.4f} "
                f"{roof_metrics['f1']:.4f} | "
                f"{complete_metrics['precision']:.4f} "
                f"{complete_metrics['recall']:.4f} "
                f"{complete_metrics['f1']:.4f}"
            )

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as output_file:
            json.dump(summary, output_file, indent=2, ensure_ascii=False)
        print(f"[v2_predict_metrics] wrote summary to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fast pseudo-3D framework evaluation for edge-aux RF matcher."
    )
    parser.add_argument(
        "--config_file",
        default=str(PROJECT_ROOT / "configs/rf_match_BONAI_dust_shuffle_edge_v4.yaml"),
    )
    # parser.add_argument(
    #     "--config_file",
    #     default=str(PROJECT_ROOT / "configs/rf_match_BONAI_dust_shuffle_edge_v2.yaml"),
    # )
    # parser.add_argument(
    #     "--checkpoint",
    #     default=str(PROJECT_ROOT / "outputs/rf_edge_aux_2104/checkpoints/latest.pth"),
    # )
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_ROOT / "outputs/rf_dust_v4_base_coord_norm_14470/checkpoints/latest.pth"),
    )
    parser.add_argument("--version", default="3d_polyworld", choices=["3d_polyworld"])
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--vertex_threshold", type=float, default=20.0)
    parser.add_argument("--edge_threshold", type=float, default=20.0)
    parser.add_argument("--building_complete_thresh", type=float, default=0.6)
    parser.add_argument("--building_match_threshold", type=float, default=64.0)
    parser.add_argument("--roof_iou_threshold", type=float, default=0.5)
    parser.add_argument("--building_complete_iou_thresh", type=float, default=0.5)
    parser.add_argument("--image_height", type=int, default=512)
    parser.add_argument("--image_width", type=int, default=512)
    parser.add_argument(
        "--output_json",
        default=str(PROJECT_ROOT / "metrics/building_graph_metrics.json"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    evaluate_model(parse_args())
