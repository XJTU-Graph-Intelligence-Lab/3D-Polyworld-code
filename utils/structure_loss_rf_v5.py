import numpy as np
import torch
import torch.nn.functional as F


def _extract_offset_priors_tensor(building_meta, device, dtype):
    """Collect all GT building offsets in one image as weak geometric priors."""
    offsets = []
    for instance in building_meta.get("instances", []):
        offset = np.asarray(instance.get("offset_yx", [0.0, 0.0]), dtype=np.float32)
        if offset.shape == (2,):
            offsets.append(offset)

    if len(offsets) == 0:
        return torch.zeros((0, 2), device=device, dtype=dtype)

    offsets = np.unique(np.stack(offsets, axis=0), axis=0).astype(np.float32)
    return torch.from_numpy(offsets).to(device=device, dtype=dtype)


def _build_priority_pair_mask(gt_perm, pseudo_perm=None):
    """Merge GT and pseudo matches with GT priority and one-to-one safety.

    The RF dust matrix contains an extra last row / column for unmatched
    assignments. Structural losses should only use real roof-foot pairs, so
    we keep the inner `N x M` region and add pseudo pairs only when they do
    not conflict with existing GT matches.
    """
    pair_mask = gt_perm[:, :-1, :-1] > 0
    if pseudo_perm is None:
        return pair_mask

    pseudo_mask = pseudo_perm[:, :-1, :-1] > 0
    batch_size = pair_mask.shape[0]

    for b in range(batch_size):
        used_roof = set(torch.nonzero(pair_mask[b].any(dim=1), as_tuple=False).view(-1).tolist())
        used_foot = set(torch.nonzero(pair_mask[b].any(dim=0), as_tuple=False).view(-1).tolist())
        pseudo_pairs = torch.nonzero(pseudo_mask[b], as_tuple=False)
        for roof_idx, foot_idx in pseudo_pairs.tolist():
            if roof_idx in used_roof or foot_idx in used_foot:
                continue
            pair_mask[b, roof_idx, foot_idx] = True
            used_roof.add(roof_idx)
            used_foot.add(foot_idx)

    return pair_mask


def _build_match_mapping(pair_mask_b):
    """Convert a pair mask into roof-to-foot and foot-to-roof index maps."""
    num_roof, num_foot = pair_mask_b.shape
    roof_to_foot = torch.full((num_roof,), -1, device=pair_mask_b.device, dtype=torch.long)
    foot_to_roof = torch.full((num_foot,), -1, device=pair_mask_b.device, dtype=torch.long)

    pairs = torch.nonzero(pair_mask_b, as_tuple=False)
    if pairs.numel() == 0:
        return roof_to_foot, foot_to_roof, pairs

    roof_to_foot[pairs[:, 0]] = pairs[:, 1]
    foot_to_roof[pairs[:, 1]] = pairs[:, 0]
    return roof_to_foot, foot_to_roof, pairs


def _extract_connected_components(adj_matrix):
    """Return connected components from a boolean adjacency matrix."""
    num_nodes = int(adj_matrix.shape[0])
    if num_nodes == 0:
        return []

    visited = torch.zeros(num_nodes, device=adj_matrix.device, dtype=torch.bool)
    components = []

    for start in range(num_nodes):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        component = []

        while stack:
            node = stack.pop()
            component.append(node)
            neighbors = torch.nonzero(adj_matrix[node], as_tuple=False).view(-1).tolist()
            for neigh in neighbors:
                if not visited[neigh]:
                    visited[neigh] = True
                    stack.append(neigh)

        components.append(component)

    return components


def compute_offset_weak_supervision_loss(
    roof_graph,
    foot_graph,
    gt_perm,
    pseudo_perm,
    building_meta_batch,
):
    """Weakly pull matched side-edge offsets toward the GT offset prior set."""
    pair_mask = _build_priority_pair_mask(gt_perm, pseudo_perm)
    total_loss = roof_graph.new_tensor(0.0)
    total_pairs = 0
    valid_images = 0

    for b in range(roof_graph.shape[0]):
        priors = _extract_offset_priors_tensor(
            building_meta_batch[b], roof_graph.device, roof_graph.dtype
        )
        if priors.shape[0] == 0:
            continue

        pairs = torch.nonzero(pair_mask[b], as_tuple=False)
        if pairs.numel() == 0:
            continue

        roof_points = roof_graph[b, pairs[:, 0]].float()
        foot_points = foot_graph[b, pairs[:, 1]].float()
        pair_offsets = roof_points - foot_points

        offset_residual = torch.abs(
            pair_offsets.unsqueeze(1) - priors.unsqueeze(0)
        ).sum(dim=-1)
        best_residual = offset_residual.min(dim=1).values

        total_loss = total_loss + best_residual.mean()
        total_pairs += int(pairs.shape[0])
        valid_images += 1

    if valid_images == 0:
        return roof_graph.new_tensor(0.0), {"offset_pairs": 0.0}

    return total_loss / valid_images, {"offset_pairs": float(total_pairs)}


def compute_side_direction_consistency_loss(
    roof_graph,
    foot_graph,
    roof_adj,
    gt_perm,
    pseudo_perm,
):
    """Encourage neighboring side edges to have similar directions.

    For each roof edge `(i, k)`, if both roof vertices are matched to foot
    vertices `(m, n)`, we compare the two side-edge directions:
    - roof_i -> foot_m
    - roof_k -> foot_n
    """
    pair_mask = _build_priority_pair_mask(gt_perm, pseudo_perm)
    total_loss = roof_graph.new_tensor(0.0)
    total_edges = 0
    valid_images = 0
    eps = 1e-6

    for b in range(roof_graph.shape[0]):
        roof_to_foot, _, _ = _build_match_mapping(pair_mask[b])
        matched_mask = roof_to_foot >= 0
        if matched_mask.sum() < 2:
            continue

        adj = roof_adj[b].bool()
        adj = adj & matched_mask.unsqueeze(1) & matched_mask.unsqueeze(0)
        adj.fill_diagonal_(False)
        edges = torch.nonzero(adj, as_tuple=False)
        if edges.numel() == 0:
            continue

        roof_i = roof_graph[b, edges[:, 0]].float()
        roof_k = roof_graph[b, edges[:, 1]].float()
        foot_m = foot_graph[b, roof_to_foot[edges[:, 0]]].float()
        foot_n = foot_graph[b, roof_to_foot[edges[:, 1]]].float()

        side_vec_1 = F.normalize(foot_m - roof_i, dim=-1, eps=eps)
        side_vec_2 = F.normalize(foot_n - roof_k, dim=-1, eps=eps)
        cosine = torch.clamp((side_vec_1 * side_vec_2).sum(dim=-1), min=-1.0, max=1.0)
        loss_b = 1.0 - cosine

        total_loss = total_loss + loss_b.mean()
        total_edges += int(edges.shape[0])
        valid_images += 1

    if valid_images == 0:
        return roof_graph.new_tensor(0.0), {"direction_edges": 0.0}

    return total_loss / valid_images, {"direction_edges": float(total_edges)}


def compute_local_quadrilateral_consistency_loss(
    roof_graph,
    foot_graph,
    roof_adj,
    gt_perm,
    pseudo_perm,
):
    """Regularize each local roof-edge / foot-edge quadrilateral softly.

    First V5 version keeps the rule intentionally simple:
    - top-edge length should be close to bottom-edge length
    - the two side-edge lengths should be close to each other
    """
    pair_mask = _build_priority_pair_mask(gt_perm, pseudo_perm)
    total_loss = roof_graph.new_tensor(0.0)
    total_edges = 0
    valid_images = 0
    eps = 1e-6

    for b in range(roof_graph.shape[0]):
        roof_to_foot, _, _ = _build_match_mapping(pair_mask[b])
        matched_mask = roof_to_foot >= 0
        if matched_mask.sum() < 2:
            continue

        adj = roof_adj[b].bool()
        adj = adj & matched_mask.unsqueeze(1) & matched_mask.unsqueeze(0)
        adj.fill_diagonal_(False)
        edges = torch.nonzero(adj, as_tuple=False)
        if edges.numel() == 0:
            continue

        roof_i = roof_graph[b, edges[:, 0]].float()
        roof_k = roof_graph[b, edges[:, 1]].float()
        foot_m = foot_graph[b, roof_to_foot[edges[:, 0]]].float()
        foot_n = foot_graph[b, roof_to_foot[edges[:, 1]]].float()

        top_len = torch.linalg.norm(roof_k - roof_i, dim=-1)
        bottom_len = torch.linalg.norm(foot_n - foot_m, dim=-1)
        side_len_1 = torch.linalg.norm(foot_m - roof_i, dim=-1)
        side_len_2 = torch.linalg.norm(foot_n - roof_k, dim=-1)

        top_bottom_gap = torch.abs(top_len - bottom_len) / ((top_len + bottom_len) * 0.5 + eps)
        side_gap = torch.abs(side_len_1 - side_len_2) / (
            (side_len_1 + side_len_2) * 0.5 + eps
        )
        loss_b = top_bottom_gap + side_gap

        total_loss = total_loss + loss_b.mean()
        total_edges += int(edges.shape[0])
        valid_images += 1

    if valid_images == 0:
        return roof_graph.new_tensor(0.0), {"quadrilateral_edges": 0.0}

    return total_loss / valid_images, {"quadrilateral_edges": float(total_edges)}


def compute_building_level_side_consistency_loss(
    roof_graph,
    foot_graph,
    roof_adj,
    gt_perm,
    pseudo_perm,
    direction_weight=1.0,
    length_weight=1.0,
):
    """Regularize all valid side edges inside each roof-connected building.

    Design:
    - use GT+pseudo roof-foot matches to build side edges
    - use roof adjacency connected components as building partitions
    - inside one building, only keep roof vertices that actually participate in
      at least one roof edge
    - make all side-edge directions close to the building's mean side direction
    - make all side-edge lengths close to the building's mean side length

    The returned scalar is:
        direction_weight * direction_loss + length_weight * length_loss
    averaged over valid buildings.
    """
    pair_mask = _build_priority_pair_mask(gt_perm, pseudo_perm)
    total_loss = roof_graph.new_tensor(0.0)
    total_buildings = 0
    total_side_edges = 0
    eps = 1e-6

    for b in range(roof_graph.shape[0]):
        roof_to_foot, _, _ = _build_match_mapping(pair_mask[b])
        matched_mask = roof_to_foot >= 0
        if matched_mask.sum() < 2:
            continue

        adj = roof_adj[b].bool()
        adj = adj & matched_mask.unsqueeze(1) & matched_mask.unsqueeze(0)
        adj.fill_diagonal_(False)
        if not adj.any():
            continue

        components = _extract_connected_components(adj)
        for component in components:
            if len(component) < 2:
                continue

            component_idx = torch.as_tensor(component, device=adj.device, dtype=torch.long)
            local_adj = adj.index_select(0, component_idx).index_select(1, component_idx)
            local_degree = local_adj.sum(dim=1)
            active_local_mask = local_degree > 0
            if active_local_mask.sum() < 2:
                continue

            active_idx = component_idx[active_local_mask]
            roof_points = roof_graph[b, active_idx].float()
            foot_points = foot_graph[b, roof_to_foot[active_idx]].float()
            side_vec = foot_points - roof_points
            side_len = torch.linalg.norm(side_vec, dim=-1)
            valid_side_mask = side_len > eps
            if valid_side_mask.sum() < 2:
                continue

            side_vec = side_vec[valid_side_mask]
            side_len = side_len[valid_side_mask]
            side_dir = F.normalize(side_vec, dim=-1, eps=eps)

            mean_dir = F.normalize(side_dir.mean(dim=0, keepdim=True), dim=-1, eps=eps)
            cosine = torch.clamp((side_dir * mean_dir).sum(dim=-1), min=-1.0, max=1.0)
            direction_loss = (1.0 - cosine).mean()

            mean_len = side_len.mean()
            length_loss = (
                torch.abs(side_len - mean_len) / (mean_len + eps)
            ).mean()

            building_loss = (
                float(direction_weight) * direction_loss
                + float(length_weight) * length_loss
            )
            total_loss = total_loss + building_loss
            total_buildings += 1
            total_side_edges += int(valid_side_mask.sum().item())

    if total_buildings == 0:
        return roof_graph.new_tensor(0.0), {
            "building_side_consistency_buildings": 0.0,
            "building_side_consistency_edges": 0.0,
        }

    return total_loss / total_buildings, {
        "building_side_consistency_buildings": float(total_buildings),
        "building_side_consistency_edges": float(total_side_edges),
    }
