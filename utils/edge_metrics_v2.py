import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _to_numpy_points(points):
    if isinstance(points, torch.Tensor):
        return points.detach().cpu().numpy().astype(np.float32)
    return np.asarray(points, dtype=np.float32)


def _valid_points(points):
    points = _to_numpy_points(points)
    if points.size == 0:
        return points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected point array of shape [N, 2], got {points.shape}")
    return points


def _edge_distance(edge_a, edge_b):
    a1, a2 = edge_a
    b1, b2 = edge_b
    forward = np.linalg.norm(a1 - b1) + np.linalg.norm(a2 - b2)
    reverse = np.linalg.norm(a1 - b2) + np.linalg.norm(a2 - b1)
    return 0.5 * min(forward, reverse)


def _greedy_match_distance_matrix(distance_matrix, threshold):
    if distance_matrix.size == 0:
        return 0
    flat_indices = np.argsort(distance_matrix, axis=None)
    used_pred = set()
    used_gt = set()
    tp = 0
    num_gt = distance_matrix.shape[1]
    for flat_idx in flat_indices:
        pred_idx, gt_idx = np.unravel_index(flat_idx, distance_matrix.shape)
        if distance_matrix[pred_idx, gt_idx] > threshold:
            break
        if pred_idx in used_pred or gt_idx in used_gt:
            continue
        used_pred.add(pred_idx)
        used_gt.add(gt_idx)
        tp += 1
        if len(used_gt) >= num_gt:
            break
    return tp


def point_detection_stats(pred_points, gt_points, threshold):
    pred_points = _valid_points(pred_points)
    gt_points = _valid_points(gt_points)
    if len(pred_points) == 0 and len(gt_points) == 0:
        return {"tp": 0, "fp": 0, "fn": 0}
    if len(pred_points) == 0:
        return {"tp": 0, "fp": 0, "fn": int(len(gt_points))}
    if len(gt_points) == 0:
        return {"tp": 0, "fp": int(len(pred_points)), "fn": 0}

    distances = np.linalg.norm(pred_points[:, None, :] - gt_points[None, :, :], axis=2)
    tp = _greedy_match_distance_matrix(distances, threshold)
    fp = int(len(pred_points) - tp)
    fn = int(len(gt_points) - tp)
    return {"tp": tp, "fp": fp, "fn": fn}


def permutation_to_undirected_edges(perm_matrix, points, threshold=0.5, valid_mask=None):
    points = _valid_points(points)
    if isinstance(perm_matrix, torch.Tensor):
        perm_matrix = perm_matrix.detach().cpu().numpy()
    else:
        perm_matrix = np.asarray(perm_matrix)
    if valid_mask is not None:
        if isinstance(valid_mask, torch.Tensor):
            valid_mask = valid_mask.detach().cpu().numpy().astype(bool)
        else:
            valid_mask = np.asarray(valid_mask, dtype=bool)

    num_nodes = min(len(points), perm_matrix.shape[0], perm_matrix.shape[1])
    edges = []
    seen = set()
    for i in range(num_nodes):
        if valid_mask is not None and not valid_mask[i]:
            continue
        for j in range(num_nodes):
            if i == j:
                continue
            if valid_mask is not None and not valid_mask[j]:
                continue
            if perm_matrix[i, j] < threshold:
                continue
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            edges.append((points[i], points[j]))
    return edges


def rf_logprob_to_side_edges(log_prob, roof_points, foot_points, score_threshold=0.0):
    roof_points = _valid_points(roof_points)
    foot_points = _valid_points(foot_points)
    if isinstance(log_prob, torch.Tensor):
        coupling = torch.exp(log_prob).detach().cpu().numpy()
    else:
        coupling = np.exp(np.asarray(log_prob))
    if coupling.ndim != 2:
        raise ValueError(f"Expected rf coupling [N+1, M+1], got {coupling.shape}")
    if coupling.shape[0] == 0 or coupling.shape[1] == 0:
        return []

    assignment = np.zeros_like(coupling)
    row_ind, col_ind = linear_sum_assignment(-coupling)
    assignment[row_ind, col_ind] = 1

    num_roof = min(len(roof_points), coupling.shape[0] - 1)
    num_foot = min(len(foot_points), coupling.shape[1] - 1)

    edges = []
    for i in range(num_roof):
        matched_cols = np.where(assignment[i] == 1)[0]
        if len(matched_cols) == 0:
            continue
        j = int(matched_cols[0])
        if j >= num_foot:
            continue
        if coupling[i, j] < score_threshold:
            continue
        edges.append((roof_points[i], foot_points[j]))
    return edges


def rf_gt_matrix_to_side_edges(gt_matrix_dust, roof_points, foot_points):
    roof_points = _valid_points(roof_points)
    foot_points = _valid_points(foot_points)
    if isinstance(gt_matrix_dust, torch.Tensor):
        gt_matrix_dust = gt_matrix_dust.detach().cpu().numpy()
    else:
        gt_matrix_dust = np.asarray(gt_matrix_dust)

    num_roof = min(len(roof_points), gt_matrix_dust.shape[0] - 1)
    num_foot = min(len(foot_points), gt_matrix_dust.shape[1] - 1)
    edges = []
    for i in range(num_roof):
        for j in range(num_foot):
            if gt_matrix_dust[i, j] > 0.5:
                edges.append((roof_points[i], foot_points[j]))
    return edges


def edge_detection_stats(pred_edges, gt_edges, threshold):
    if len(pred_edges) == 0 and len(gt_edges) == 0:
        return {"tp": 0, "fp": 0, "fn": 0}
    if len(pred_edges) == 0:
        return {"tp": 0, "fp": 0, "fn": int(len(gt_edges))}
    if len(gt_edges) == 0:
        return {"tp": 0, "fp": int(len(pred_edges)), "fn": 0}

    distance_matrix = np.zeros((len(pred_edges), len(gt_edges)), dtype=np.float32)
    for i, pred_edge in enumerate(pred_edges):
        for j, gt_edge in enumerate(gt_edges):
            distance_matrix[i, j] = _edge_distance(pred_edge, gt_edge)

    tp = _greedy_match_distance_matrix(distance_matrix, threshold)
    fp = int(len(pred_edges) - tp)
    fn = int(len(gt_edges) - tp)
    return {"tp": tp, "fp": fp, "fn": fn}


def counts_to_prf(tp, fp, fn):
    precision = float(tp) / max(float(tp + fp), 1.0)
    recall = float(tp) / max(float(tp + fn), 1.0)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def accumulate_stats(total_stats, batch_stats):
    for key in ("tp", "fp", "fn"):
        total_stats[key] += int(batch_stats[key])
    return total_stats


def init_count_stats():
    return {"tp": 0, "fp": 0, "fn": 0}
