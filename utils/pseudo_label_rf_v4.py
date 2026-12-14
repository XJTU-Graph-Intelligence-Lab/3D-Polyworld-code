import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _as_numpy_points(points):
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def _extract_offset_priors(building_meta):
    """Collect offset priors from all GT buildings in the image.

    V4 update:
    - do not partition predicted points by GT building regions;
    - only borrow GT offsets as geometric guidance;
    - let all predicted roof / foot points participate in one global match.
    """
    offsets = []
    for instance in building_meta.get("instances", []):
        offset = np.asarray(instance.get("offset_yx", [0.0, 0.0]), dtype=np.float32)
        if offset.shape == (2,):
            offsets.append(offset)
    if len(offsets) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    offsets = np.stack(offsets, axis=0)
    offsets = np.unique(offsets, axis=0)
    return offsets.astype(np.float32)


def _pair_cost_with_offset_priors(roof_point, foot_point, offset_priors, cfg):
    """Compare a predicted pair vector with every image-level offset prior.

    For each prior, the cost combines cosine direction error and absolute
    vector-length error. The prior with the smallest joint cost represents
    the pair. There is no additional roof-foot distance term because the
    pair-vector length is already compared with the prior length.
    """
    direction_weight = float(getattr(cfg, "direction_weight", 25.0))
    length_weight = float(getattr(cfg, "length_weight", 1.0))
    eps = 1e-6

    roof_point = np.asarray(roof_point, dtype=np.float32)
    foot_point = np.asarray(foot_point, dtype=np.float32)
    pair_vector = roof_point - foot_point
    pair_length = float(np.linalg.norm(pair_vector))

    offset_priors = _as_numpy_points(offset_priors)
    if offset_priors.shape[0] == 0:
        no_prior_cost = float(
            getattr(cfg, "no_prior_cost", 2.0 * float(getattr(cfg, "dust_cost", 15.0)) + 1.0)
        )
        return no_prior_cost, 2.0, pair_length

    prior_lengths = np.linalg.norm(offset_priors, axis=1)
    valid_priors = prior_lengths > eps
    if not np.any(valid_priors) or pair_length <= eps:
        zero_vector_cost = float(
            getattr(cfg, "zero_vector_cost", 2.0 * float(getattr(cfg, "dust_cost", 15.0)) + 1.0)
        )
        return zero_vector_cost, 2.0, pair_length

    priors = offset_priors[valid_priors]
    prior_lengths = prior_lengths[valid_priors]
    cosine = np.sum(priors * pair_vector[None, :], axis=1) / (
        prior_lengths * pair_length + eps
    )
    cosine = np.clip(cosine, -1.0, 1.0)
    direction_errors = 1.0 - cosine
    length_errors = np.abs(prior_lengths - pair_length)

    prior_costs = (
        direction_weight * direction_errors
        + length_weight * length_errors
    )
    best_prior_idx = int(np.argmin(prior_costs))
    return (
        float(prior_costs[best_prior_idx]),
        float(direction_errors[best_prior_idx]),
        float(length_errors[best_prior_idx]),
    )


def _build_global_cost_matrix(roof_points, foot_points, offset_priors, cfg):
    roof_points = _as_numpy_points(roof_points)
    foot_points = _as_numpy_points(foot_points)
    if roof_points.shape[0] == 0 or foot_points.shape[0] == 0:
        return np.zeros((roof_points.shape[0], foot_points.shape[0]), dtype=np.float32)

    cost_matrix = np.zeros((roof_points.shape[0], foot_points.shape[0]), dtype=np.float32)
    for i in range(roof_points.shape[0]):
        for j in range(foot_points.shape[0]):
            cost, _, _ = _pair_cost_with_offset_priors(
                roof_points[i], foot_points[j], offset_priors, cfg
            )
            cost_matrix[i, j] = cost
    return cost_matrix


def _solve_assignment_with_dust(cost_matrix, dust_cost):
    """Solve one-to-one matching with optional unmatched roof / foot points."""
    num_roof, num_foot = cost_matrix.shape
    if num_roof == 0 and num_foot == 0:
        return [], list(range(num_roof)), list(range(num_foot))

    large_cost = max(float(np.max(cost_matrix)) if cost_matrix.size > 0 else 0.0, dust_cost) + 1e5
    aug_size = num_roof + num_foot
    aug = np.full((aug_size, aug_size), large_cost, dtype=np.float32)

    if num_roof > 0 and num_foot > 0:
        aug[:num_roof, :num_foot] = cost_matrix

    for i in range(num_roof):
        aug[i, num_foot + i] = dust_cost
    for j in range(num_foot):
        aug[num_roof + j, j] = dust_cost
    aug[num_roof:, num_foot:] = 0.0

    row_ind, col_ind = linear_sum_assignment(aug)

    matches = []
    unmatched_roof = []
    unmatched_foot = []
    for row, col in zip(row_ind.tolist(), col_ind.tolist()):
        if row < num_roof and col < num_foot:
            matches.append((row, col))
        elif row < num_roof and col >= num_foot:
            unmatched_roof.append(row)
        elif row >= num_roof and col < num_foot:
            unmatched_foot.append(col)

    unmatched_roof = sorted(set(unmatched_roof))
    unmatched_foot = sorted(set(unmatched_foot))
    return matches, unmatched_roof, unmatched_foot


def _connected_roof_mask(roof_permutation, roof_valid_mask, cfg):
    """Keep valid roof vertices that participate in the predicted roof graph."""
    roof_valid_mask = np.asarray(roof_valid_mask, dtype=bool).reshape(-1)
    num_roof = roof_valid_mask.size
    permutation = np.asarray(roof_permutation)
    if permutation.ndim != 2 or permutation.shape[0] < num_roof or permutation.shape[1] < num_roof:
        raise ValueError(
            "roof_permutation must contain an NxN roof adjacency matrix, "
            f"got shape={permutation.shape}, num_roof={num_roof}"
        )

    threshold = float(getattr(cfg, "roof_connectivity_threshold", 0.5))
    edge_mask = permutation[:num_roof, :num_roof] > threshold
    np.fill_diagonal(edge_mask, False)
    edge_mask &= roof_valid_mask[:, None] & roof_valid_mask[None, :]

    # The roof assignment can be directed. Treat either direction as a
    # topological connection when deciding whether a vertex is trustworthy.
    undirected_edge_mask = edge_mask | edge_mask.T
    roof_degree = undirected_edge_mask.sum(axis=1)
    min_degree = max(1, int(getattr(cfg, "min_roof_degree", 1)))
    connected_mask = roof_valid_mask & (roof_degree >= min_degree)
    return connected_mask, roof_degree


def build_global_pseudo_matches_from_points(
    roof_points,
    foot_points,
    roof_valid_mask,
    foot_valid_mask,
    roof_permutation,
    building_meta,
    cfg,
):
    """Create pseudo matches from topologically connected roof vertices.

    This version does not use GT regions for assignment.
    Valid foot points and connected predicted roof points join one image-level
    global Hungarian matching, guided only by the GT offset prior set.
    """
    roof_points = _as_numpy_points(roof_points)
    foot_points = _as_numpy_points(foot_points)
    roof_valid_mask = np.asarray(roof_valid_mask, dtype=bool)
    foot_valid_mask = np.asarray(foot_valid_mask, dtype=bool)

    connected_roof_mask, roof_degree = _connected_roof_mask(
        roof_permutation, roof_valid_mask, cfg
    )
    roof_idx = np.where(connected_roof_mask)[0]
    foot_idx = np.where(foot_valid_mask)[0]
    valid_roof = roof_points[roof_idx] if roof_idx.size > 0 else np.zeros((0, 2), dtype=np.float32)
    valid_foot = foot_points[foot_idx] if foot_idx.size > 0 else np.zeros((0, 2), dtype=np.float32)

    offset_priors = _extract_offset_priors(building_meta)
    cost_matrix = _build_global_cost_matrix(valid_roof, valid_foot, offset_priors, cfg)
    matches_local, unmatched_roof_local, unmatched_foot_local = _solve_assignment_with_dust(
        cost_matrix, dust_cost=float(getattr(cfg, "dust_cost", 20.0))
    )

    matches = []
    for local_r, local_f in matches_local:
        global_r = int(roof_idx[local_r])
        global_f = int(foot_idx[local_f])
        matches.append((global_r, global_f))

    unmatched_roof = [int(roof_idx[i]) for i in unmatched_roof_local]
    unmatched_foot = [int(foot_idx[i]) for i in unmatched_foot_local]

    debug = {
        "offset_priors": offset_priors,
        "num_valid_roof": int(roof_valid_mask.sum()),
        "num_connected_roof": int(roof_idx.size),
        "num_filtered_isolated_roof": int(roof_valid_mask.sum() - roof_idx.size),
        "num_valid_foot": int(foot_idx.size),
        "connected_roof_mask": connected_roof_mask,
        "roof_degree": roof_degree,
    }
    return matches, unmatched_roof, unmatched_foot, debug


def build_pseudo_rf_permutation_batch(
    roof_graph,
    foot_graph,
    roof_valid_mask,
    foot_valid_mask,
    roof_permutation,
    building_meta_batch,
    cfg,
    device,
):
    """Build a pseudo dust-style RF permutation matrix online."""
    roof_np = roof_graph.detach().cpu().numpy().astype(np.float32)
    foot_np = foot_graph.detach().cpu().numpy().astype(np.float32)
    roof_valid_np = roof_valid_mask.detach().cpu().numpy().astype(bool)
    foot_valid_np = foot_valid_mask.detach().cpu().numpy().astype(bool)
    roof_permutation_np = roof_permutation.detach().cpu().numpy()

    batch_size, num_roof, _ = roof_np.shape
    num_foot = foot_np.shape[1]
    pseudo = np.zeros((batch_size, num_roof + 1, num_foot + 1), dtype=np.float32)

    total_matches = 0
    total_valid_roof = 0
    total_connected_roof = 0
    total_filtered_isolated_roof = 0
    total_valid_foot = 0

    for b in range(batch_size):
        matches, unmatched_roof, unmatched_foot, debug = build_global_pseudo_matches_from_points(
            roof_np[b],
            foot_np[b],
            roof_valid_np[b],
            foot_valid_np[b],
            roof_permutation_np[b],
            building_meta_batch[b],
            cfg,
        )

        total_valid_roof += debug["num_valid_roof"]
        total_connected_roof += debug["num_connected_roof"]
        total_filtered_isolated_roof += debug["num_filtered_isolated_roof"]
        total_valid_foot += debug["num_valid_foot"]

        for roof_idx, foot_idx in matches:
            pseudo[b, roof_idx, foot_idx] = 1.0
            total_matches += 1

        for roof_idx in unmatched_roof:
            pseudo[b, roof_idx, num_foot] = 1.0

        for foot_idx in unmatched_foot:
            pseudo[b, num_roof, foot_idx] = 1.0

    pseudo_tensor = torch.from_numpy(pseudo).to(device=device, dtype=torch.float32)
    stats = {
        "pseudo_pairs": float(total_matches),
        "valid_roof_points": float(total_valid_roof),
        "connected_roof_points": float(total_connected_roof),
        "filtered_isolated_roof_points": float(total_filtered_isolated_roof),
        "valid_foot_points": float(total_valid_foot),
    }
    return pseudo_tensor, stats


def compute_positive_matching_loss(log_prob, positive_mask):
    positive_mask = positive_mask.bool().clone()
    if positive_mask.ndim < 2:
        raise ValueError(
            f"Expected a dust-style matching mask with at least 2 dimensions, "
            f"got shape={tuple(positive_mask.shape)}"
        )

    # Pseudo supervision only trusts explicit roof-foot pairs. Unmatched
    # pseudo points are bookkeeping for assignment and must not train dustbin.
    positive_mask[..., -1, :] = False
    positive_mask[..., :, -1] = False
    selected = torch.masked_select(log_prob, positive_mask)
    if selected.numel() == 0:
        return log_prob.new_tensor(0.0), 0
    return -selected.mean(), int(selected.numel())
