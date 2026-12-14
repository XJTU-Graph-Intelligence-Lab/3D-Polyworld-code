import numpy as np
import torch

from .roof_topology_dataset_base import build_dataset_aug as _BaseBuildDatasetAug


def _clip_vertices_to_window(vertices, window_size):
    """Clamp transformed keypoints back into the valid image window.

    Albumentations geometric transforms such as ShiftScaleRotate may return
    keypoints slightly outside [0, window_size - 1]. We clip them here so
    downstream mask indexing and graph construction do not hit OOB positions.
    """
    vertices = np.asarray(vertices, dtype=np.int32).reshape(-1, 2)
    if len(vertices) == 0:
        return vertices
    return np.clip(vertices, 0, int(window_size) - 1).astype(np.int32)


def _rebuild_gt_index_from_transformed_vertices(original_vertices, transformed_vertices, gt_index):
    """Rebuild coord->index map after transform using the original vertex order.

    Notes:
    - The matching is order-preserving: the i-th transformed vertex still
      inherits the original supervision index of the i-th input vertex.
    - If clipping makes two vertices collapse onto the same coordinate, we keep
      the first one to avoid later keys being silently overwritten in a less
      predictable order.
    """
    rebuilt = {}
    for (orig_y, orig_x), (new_y, new_x) in zip(
        np.asarray(original_vertices, dtype=np.int32).reshape(-1, 2),
        np.asarray(transformed_vertices, dtype=np.int32).reshape(-1, 2),
    ):
        original_key = (int(orig_y), int(orig_x))
        transformed_key = (int(new_y), int(new_x))
        if original_key not in gt_index:
            continue
        if transformed_key in rebuilt:
            continue
        rebuilt[transformed_key] = gt_index[original_key]
    return rebuilt


class build_dataset_aug(_BaseBuildDatasetAug):
    """Safe transform variant of dataset1.build_dataset_aug.

    This wrapper keeps dataset1's original logic and only patches the
    post-transform coordinate path:
    1. clip transformed roof/foot vertices into the valid image range;
    2. rebuild gt_index with the clipped coordinates.
    """

    def __getitem__(self, indx):
        (
            image,
            roof_vertices,
            roof_gt_index,
            roof_gt_permutation_matrix,
            foot_vertices,
            foot_gt_index,
            rf_gt_permutation_matrix,
            mask,
            roof_corner_mask,
            foot_corner_mask,
            image_id,
        ) = super().__getitem__(indx)

        if not self.transform:
            return (
                image,
                roof_vertices,
                roof_gt_index,
                roof_gt_permutation_matrix,
                foot_vertices,
                foot_gt_index,
                rf_gt_permutation_matrix,
                mask,
                roof_corner_mask,
                foot_corner_mask,
                image_id,
            )

        roof_vertices_np = _clip_vertices_to_window(roof_vertices, self.window_size)
        foot_vertices_np = _clip_vertices_to_window(foot_vertices, self.window_size)

        # Rebuild coordinate->index supervision after clipping so any later
        # lookup by transformed coordinate stays inside the image window.
        roof_gt_index_fixed = _rebuild_gt_index_from_transformed_vertices(
            roof_vertices, roof_vertices_np, roof_gt_index
        )
        foot_gt_index_fixed = _rebuild_gt_index_from_transformed_vertices(
            foot_vertices, foot_vertices_np, foot_gt_index
        )

        if isinstance(roof_corner_mask, torch.Tensor):
            roof_corner_mask = roof_corner_mask.clone()
        if isinstance(foot_corner_mask, torch.Tensor):
            foot_corner_mask = foot_corner_mask.clone()

        return (
            image,
            roof_vertices_np,
            roof_gt_index_fixed,
            roof_gt_permutation_matrix,
            foot_vertices_np,
            foot_gt_index_fixed,
            rf_gt_permutation_matrix,
            mask,
            roof_corner_mask,
            foot_corner_mask,
            image_id,
        )
