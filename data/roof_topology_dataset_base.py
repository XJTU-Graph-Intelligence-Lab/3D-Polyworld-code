import os
from skimage import io
from pycocotools.coco import COCO
import torch
import numpy as np
from torch.utils.data import Dataset
import json
from pathlib import Path
import random
from pycocotools import mask as cocomask
import torch.nn.functional as F
from skimage.transform import resize
from torchvision import transforms
import math
import albumentations as A
import matplotlib.pyplot as plt
import cv2


def _vertex_hits_mask(vertices, mask_tensor):
    if isinstance(mask_tensor, torch.Tensor):
        mask = mask_tensor.detach().cpu().numpy()
    else:
        mask = np.asarray(mask_tensor)

    vertices = np.asarray(vertices, dtype=np.int64)
    if vertices.size == 0:
        return True, []

    h, w = mask.shape[-2:]
    failures = []
    for idx, (y, x) in enumerate(vertices):
        if not (0 <= y < h and 0 <= x < w):
            failures.append(
                {
                    "vertex_id": int(idx),
                    "vertex": (int(y), int(x)),
                    "reason": "out_of_bounds",
                }
            )
            continue
        if mask[y, x] <= 0:
            failures.append(
                {
                    "vertex_id": int(idx),
                    "vertex": (int(y), int(x)),
                    "reason": "mask_miss",
                }
            )
    return len(failures) == 0, failures


def _index_matches_vertices(vertices, gt_index):
    vertices = np.asarray(vertices, dtype=np.int64)
    failures = []
    for coord, idx in gt_index.items():
        y, x = int(coord[0]), int(coord[1])
        if idx >= len(vertices):
            failures.append(
                {
                    "coord": (y, x),
                    "index": int(idx),
                    "reason": "index_out_of_range",
                }
            )
            continue
        vy, vx = vertices[idx]
        if int(vy) != y or int(vx) != x:
            failures.append(
                {
                    "coord": (y, x),
                    "index": int(idx),
                    "vertex_at_index": (int(vy), int(vx)),
                    "reason": "index_vertex_mismatch",
                }
            )
    return len(failures) == 0, failures


def test_build_dataset_aug_transform(
    annotation_name,
    cache_path="./datasets/bonai",
    dataset_type="relabel",
    sample_indices=None,
    max_samples=8,
):
    """
    Quick consistency test for build_dataset_aug with albumentations transforms.

    It verifies that:
    1. transformed roof/foot vertices still hit their corresponding corner masks
    2. gt_index still points to the correct transformed vertex coordinates
    3. output image/mask shapes stay valid
    """
    if sample_indices is None:
        sample_indices = list(range(max_samples))

    transform = A.Compose(
        [
            A.RandomRotate90(p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
        ],
        keypoint_params=A.KeypointParams(format="yx", remove_invisible=False),
    )

    dataset = build_dataset_aug(
        annotation_name=annotation_name,
        cache_path=cache_path,
        dataset_type=dataset_type,
        transform=transform,
        add_noise=False,
        shuffle=False,
    )

    results = []
    for sample_index in sample_indices[:max_samples]:
        image, roof_vertices, roof_gt_index, _, foot_vertices, foot_gt_index, _, mask, roof_corner_mask, foot_corner_mask, image_id = dataset[sample_index]

        sample_result = {
            "sample_index": int(sample_index),
            "image_id": int(image_id),
            "image_shape": tuple(image.shape),
            "mask_shape": tuple(mask.shape),
            "roof_vertex_count": int(len(roof_vertices)),
            "foot_vertex_count": int(len(foot_vertices)),
            "roof_mask_ok": True,
            "foot_mask_ok": True,
            "roof_index_ok": True,
            "foot_index_ok": True,
            "failures": [],
        }

        roof_mask_ok, roof_mask_failures = _vertex_hits_mask(roof_vertices, roof_corner_mask)
        foot_mask_ok, foot_mask_failures = _vertex_hits_mask(foot_vertices, foot_corner_mask)
        roof_index_ok, roof_index_failures = _index_matches_vertices(roof_vertices, roof_gt_index)
        foot_index_ok, foot_index_failures = _index_matches_vertices(foot_vertices, foot_gt_index)

        sample_result["roof_mask_ok"] = roof_mask_ok
        sample_result["foot_mask_ok"] = foot_mask_ok
        sample_result["roof_index_ok"] = roof_index_ok
        sample_result["foot_index_ok"] = foot_index_ok

        if image.ndim != 3 or image.shape[0] != 3:
            sample_result["failures"].append(
                {"reason": "bad_image_shape", "image_shape": tuple(image.shape)}
            )
        if mask.ndim != 2:
            sample_result["failures"].append(
                {"reason": "bad_mask_shape", "mask_shape": tuple(mask.shape)}
            )
        if not roof_mask_ok:
            sample_result["failures"].append(
                {"reason": "roof_vertices_do_not_hit_mask", "details": roof_mask_failures[:10]}
            )
        if not foot_mask_ok:
            sample_result["failures"].append(
                {"reason": "foot_vertices_do_not_hit_mask", "details": foot_mask_failures[:10]}
            )
        if not roof_index_ok:
            sample_result["failures"].append(
                {"reason": "roof_gt_index_mismatch", "details": roof_index_failures[:10]}
            )
        if not foot_index_ok:
            sample_result["failures"].append(
                {"reason": "foot_gt_index_mismatch", "details": foot_index_failures[:10]}
            )

        results.append(sample_result)

    all_passed = all(len(item["failures"]) == 0 for item in results)
    summary = {
        "all_passed": all_passed,
        "num_checked": len(results),
        "results": results,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def _image_to_numpy_hwc(image):
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
        if image.ndim == 3 and image.shape[0] in (1, 3):
            image = np.transpose(image, (1, 2, 0))
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.max() <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _build_edges_from_perm(vertices, permutation_matrix):
    vertices = np.asarray(vertices, dtype=np.int64)
    perm = np.asarray(permutation_matrix)
    edges = []
    valid_n = len(vertices)
    if perm.ndim != 2 or valid_n == 0:
        return edges

    sub_perm = perm[:valid_n, :valid_n]
    rows, cols = np.where(sub_perm > 0.5)
    for src, dst in zip(rows.tolist(), cols.tolist()):
        if src == dst:
            continue
        edges.append((src, dst))
    return edges


def _overlay_mask(ax, mask, color=(0.0, 1.0, 0.0), alpha=0.2):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        return
    color_mask = np.zeros((*mask.shape, 4), dtype=np.float32)
    color_mask[..., 0] = color[0]
    color_mask[..., 1] = color[1]
    color_mask[..., 2] = color[2]
    color_mask[..., 3] = (mask > 0).astype(np.float32) * alpha
    ax.imshow(color_mask)


def _draw_vertices_and_edges(ax, vertices, permutation_matrix, point_color="red", edge_color="yellow", label_prefix="r"):
    vertices = np.asarray(vertices, dtype=np.int64)
    if len(vertices) == 0:
        return

    ys = vertices[:, 0]
    xs = vertices[:, 1]
    ax.scatter(xs, ys, s=18, c=point_color)

    for idx, (y, x) in enumerate(vertices):
        ax.text(x + 2, y - 2, f"{label_prefix}{idx}", color=point_color, fontsize=7)

    for src, dst in _build_edges_from_perm(vertices, permutation_matrix):
        y1, x1 = vertices[src]
        y2, x2 = vertices[dst]
        ax.plot([x1, x2], [y1, y2], color=edge_color, linewidth=1.0, alpha=0.9)


def _draw_vertices_with_radius(
    ax,
    vertices,
    radius=10,
    point_color="red",
    circle_color="yellow",
    label_prefix="r",
    draw_labels=True,
):
    vertices = np.asarray(vertices, dtype=np.int64)
    if len(vertices) == 0:
        return

    ys = vertices[:, 0]
    xs = vertices[:, 1]
    ax.scatter(xs, ys, s=20, c=point_color)

    for idx, (y, x) in enumerate(vertices):
        circle = plt.Circle((x, y), radius, fill=False, color=circle_color, linewidth=1.0, alpha=0.8)
        ax.add_patch(circle)
        if draw_labels:
            ax.text(x + 2, y - 2, f"{label_prefix}{idx}", color=point_color, fontsize=7)


def visualize_build_dataset_aug_points(
    annotation_name,
    cache_path="./datasets/bonai",
    dataset_type="relabel",
    sample_indices=None,
    num_samples=4,
    radius=10,
    transform=False,
    add_noise=False,
    shuffle=False,
    save_path=None,
):
    """
    Visualize a few samples from build_dataset_aug with labeled vertices and radius circles.
    """
    if sample_indices is None:
        sample_indices = list(range(num_samples))

    dataset = build_dataset_aug(
        annotation_name=annotation_name,
        cache_path=cache_path,
        dataset_type=dataset_type,
        transform=transform,
        add_noise=add_noise,
        shuffle=shuffle,
    )

    selected_indices = sample_indices[:num_samples]
    n = len(selected_indices)
    cols = 2
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 8 * rows))
    axes = np.atleast_1d(axes).reshape(rows, cols)

    summaries = []
    for plot_idx, sample_index in enumerate(selected_indices):
        row = plot_idx // cols
        col = plot_idx % cols
        ax = axes[row, col]

        image, roof_vertices, roof_gt_index, roof_perm, foot_vertices, foot_gt_index, _, mask, _, _, image_id = dataset[sample_index]
        image_np = _image_to_numpy_hwc(image)

        ax.imshow(image_np)
        _overlay_mask(ax, mask, color=(0.0, 1.0, 0.0), alpha=0.12)
        _draw_vertices_with_radius(
            ax,
            roof_vertices,
            radius=radius,
            point_color="red",
            circle_color="yellow",
            label_prefix="r",
        )
        _draw_vertices_with_radius(
            ax,
            foot_vertices,
            radius=radius,
            point_color="cyan",
            circle_color="deepskyblue",
            label_prefix="f",
        )
        _draw_vertices_and_edges(
            ax,
            roof_vertices,
            roof_perm,
            point_color="red",
            edge_color="orange",
            label_prefix="r",
        )
        ax.set_title(
            f"sample={sample_index}, image_id={int(image_id)}\n"
            f"roof={len(roof_vertices)}, foot={len(foot_vertices)}, radius={radius}"
        )
        ax.set_axis_off()

        summaries.append(
            {
                "sample_index": int(sample_index),
                "image_id": int(image_id),
                "roof_vertex_count": int(len(roof_vertices)),
                "foot_vertex_count": int(len(foot_vertices)),
                "roof_gt_index_size": int(len(roof_gt_index)),
                "foot_gt_index_size": int(len(foot_gt_index)),
            }
        )

    for empty_idx in range(n, rows * cols):
        row = empty_idx // cols
        col = empty_idx % cols
        axes[row, col].set_axis_off()

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"saved visualization to: {save_path}")
    else:
        plt.show()

    print(json.dumps({"samples": summaries}, indent=2, ensure_ascii=False))
    return summaries


def visualize_build_dataset_aug_transform(
    annotation_name,
    cache_path="./datasets/bonai",
    dataset_type="relabel",
    sample_index=0,
    save_path=None,
):
    """
    Visualize one sample before/after transform with vertices and roof connectivity.
    """
    transform = A.Compose(
        [
            A.RandomRotate90(p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0,
            ),
        ],
        keypoint_params=A.KeypointParams(format="yx", remove_invisible=False),
    )

    dataset_plain = build_dataset_aug(
        annotation_name=annotation_name,
        cache_path=cache_path,
        dataset_type=dataset_type,
        transform=False,
        add_noise=False,
        shuffle=False,
    )
    dataset_aug = build_dataset_aug(
        annotation_name=annotation_name,
        cache_path=cache_path,
        dataset_type=dataset_type,
        transform=transform,
        add_noise=False,
        shuffle=False,
    )

    plain = dataset_plain[sample_index]
    aug = dataset_aug[sample_index]

    plain_image, plain_roof_vertices, plain_roof_gt_index, plain_roof_perm, plain_foot_vertices, _, _, plain_mask, plain_roof_corner_mask, plain_foot_corner_mask, plain_image_id = plain
    aug_image, aug_roof_vertices, aug_roof_gt_index, aug_roof_perm, aug_foot_vertices, _, _, aug_mask, aug_roof_corner_mask, aug_foot_corner_mask, aug_image_id = aug

    plain_image_np = _image_to_numpy_hwc(plain_image)
    aug_image_np = _image_to_numpy_hwc(aug_image)

    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    panels = [
        (
            axes[0, 0],
            plain_image_np,
            plain_mask,
            plain_roof_vertices,
            plain_roof_perm,
            f"Original Image {int(plain_image_id)}",
        ),
        (
            axes[0, 1],
            aug_image_np,
            aug_mask,
            aug_roof_vertices,
            aug_roof_perm,
            f"Transformed Image {int(aug_image_id)}",
        ),
        (
            axes[1, 0],
            plain_image_np,
            plain_roof_corner_mask,
            plain_roof_vertices,
            plain_roof_perm,
            "Original Roof Corners + Edges",
        ),
        (
            axes[1, 1],
            aug_image_np,
            aug_roof_corner_mask,
            aug_roof_vertices,
            aug_roof_perm,
            "Transformed Roof Corners + Edges",
        ),
    ]

    for ax, image, mask, vertices, perm, title in panels:
        ax.imshow(image)
        _overlay_mask(ax, mask)
        _draw_vertices_and_edges(ax, vertices, perm, point_color="red", edge_color="yellow", label_prefix="r")
        ax.set_title(title)
        ax.set_axis_off()

    if len(np.asarray(plain_foot_vertices)) > 0:
        _draw_vertices_and_edges(
            axes[0, 0],
            plain_foot_vertices,
            np.zeros((len(plain_foot_vertices), len(plain_foot_vertices)), dtype=np.float32),
            point_color="cyan",
            edge_color="cyan",
            label_prefix="f",
        )
        _draw_vertices_and_edges(
            axes[0, 1],
            aug_foot_vertices,
            np.zeros((len(aug_foot_vertices), len(aug_foot_vertices)), dtype=np.float32),
            point_color="cyan",
            edge_color="cyan",
            label_prefix="f",
        )
        _overlay_mask(axes[0, 0], plain_foot_corner_mask, color=(0.0, 1.0, 1.0), alpha=0.15)
        _overlay_mask(axes[0, 1], aug_foot_corner_mask, color=(0.0, 1.0, 1.0), alpha=0.15)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"saved visualization to: {save_path}")
    else:
        plt.show()

    summary = {
        "sample_index": int(sample_index),
        "plain_image_id": int(plain_image_id),
        "aug_image_id": int(aug_image_id),
        "plain_roof_vertices": np.asarray(plain_roof_vertices, dtype=np.int64).tolist(),
        "aug_roof_vertices": np.asarray(aug_roof_vertices, dtype=np.int64).tolist(),
        "plain_roof_gt_index": {str(k): int(v) for k, v in plain_roof_gt_index.items()},
        "aug_roof_gt_index": {str(k): int(v) for k, v in aug_roof_gt_index.items()},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary

def clean_roof(indices):
    cleaned_indices = {}
    k = 0
    for i, (x, y) in enumerate(indices):
        if (x, y) not in cleaned_indices:
            cleaned_indices[(x, y)] = k
            k += 1


    for k, v in cleaned_indices.items():
        indices[v] = list(k)

    indices = indices[: len(cleaned_indices)] 
    indices = np.append(
        indices, indices[0]
    )  
    return np.array(indices).reshape(-1, 2)


def clean_foot(indices):
    cleaned_indices = {}
    k = 0

    for i, (x, y) in enumerate(indices):
        if (x, y) not in cleaned_indices:
            cleaned_indices[(x, y)] = k
            k += 1

    for k, v in cleaned_indices.items():
        indices[v] = list(k)

    indices = indices[: len(cleaned_indices)] 

    return np.array(indices).reshape(-1, 2)

def is_clockwise(xy):
    x, y = xy[:, 0], xy[:, 1]
    return (x * np.roll(y, -1)).sum() - (y * np.roll(x, -1)).sum() < 0
class build_dataset(Dataset):

    def __init__(
        self,
        annotation_name,
        img_size=512,
        cache_path="./datasets/bonai",
        max_corner_points=512,
        transform=False,
        dilation_kernel = 5,
        exclude = False,
        dataset_type = None
    ):
        self.dataset_type = dataset_type
        self.dilation_kernel = dilation_kernel
        self.transform = transform
        self.cache_path = cache_path
        self.img_annotations = COCO(annotation_name)

        self.cat_id = self.img_annotations.getCatIds()
        self.img_ids = self.img_annotations.getImgIds(catIds=self.cat_id)

        # if exclude:
        #     with open('./datasets/bonai
        #         bad = [int(i) for i in f.readlines()]
        #     self.img_ids = [i for i in self.img_ids if i not in bad]
        self.window_size = img_size
        self.corner_points = max_corner_points

    def __len__(self):
        return len(self.img_ids)


    def dilation(self, mask):
        mask = (
            F.max_pool2d(
                mask.unsqueeze(0).unsqueeze(0),
                kernel_size=self.dilation_kernel,
                stride=1,
                padding=self.dilation_kernel // 2,
            )
            .squeeze(0)
            .squeeze(0)
        )
        return mask
    

    def __getitem__(self, indx):
        idx = self.img_ids[indx]

        img = self.img_annotations.loadImgs(idx)[0]

        img_path = os.path.join(
            os.path.join(self.cache_path, "images"), img["file_name"]
        )

        image = io.imread(img_path)
        image = torch.from_numpy(image).to(torch.float32)
        image = image.permute(2, 0, 1) / 255.0

        ann_ids = self.img_annotations.getAnnIds(imgIds=idx)
        coco_annotations = self.img_annotations.loadAnns(ann_ids)

        num_objs = len(coco_annotations)
        random.shuffle(coco_annotations)  # 打乱顶点顺序

        roof_corner_mask = np.zeros((self.window_size, self.window_size))  ### 顶点mask
        foot_corner_mask = np.zeros((self.window_size, self.window_size))
        mask = np.zeros((self.window_size, self.window_size))

        roof_gt_index = {}
        foot_gt_index = {}
        r_k = 0
        f_k = 0
        roof_gt_indices = []
        foot_gt_indices = []

        for i in range(num_objs):  ### num_objs个多边形

            skip = False

            if self.dataset_type == 'raw':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["segmentation"][0]).reshape(-1,2), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["footprint_mask"]).reshape(-1,2), 1
                ).astype(int)

                if not is_clockwise(roof_corner_points):      
                    roof_corner_points = roof_corner_points[::-1]
                if not is_clockwise(foot_corner_points):      
                    foot_corner_points = foot_corner_points[::-1]



            elif self.dataset_type == 'relabel':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["roof"]), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["foot"]), 1
                ).astype(int)
            elif self.dataset_type == 'refine':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["segmentation1"]).reshape(-1,2), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["footprint1"]).reshape(-1,2), 1
                ).astype(int)
            else:
                raise ValueError("Invalid dataset type")


            roof_corner_points = np.clip(roof_corner_points, 0, self.window_size - 1)
            foot_corner_points = np.clip(foot_corner_points, 0, self.window_size - 1)
            roof_indices = clean_roof(roof_corner_points)
            foot_indices = clean_foot(foot_corner_points)



            if roof_indices.shape[0] - 1 < 3:  ### 有效的多边形顶点个数必须大于等于3
                continue
            if roof_indices.shape[0] + len(roof_gt_index) > self.corner_points:
                break

            for x, y in roof_indices[:-1]:  # 排除具有相同点的多边形
                if (x, y) in roof_gt_index:
                    skip = True
                    break
            for x, y in foot_indices:  # 排除具有相同点的多边形
                if (x, y) in foot_gt_index:
                    skip = True
                    break

            if skip:
                continue

            for x, y in roof_indices[:-1]:
                roof_gt_index[(x, y)] = r_k
                r_k += 1
            for x, y in foot_indices:
                foot_gt_index[(x, y)] = f_k
                f_k += 1

            roof_corner_mask[roof_indices[:-1][:, 0], roof_indices[:-1][:, 1]] = (
                1  ### 顶点根据位置mask
            )
            foot_corner_mask[foot_indices[:, 0], foot_indices[:, 1]] = (
                1  ### 顶点根据位置mask
            )
            roof_gt_indices.append(roof_indices.tolist())
            foot_gt_indices.append(foot_indices.tolist())

            # 记录多边形掩膜
            # print(coco_annotations[i]["segmentation"])
            if self.dataset_type == 'raw':
                rle = cocomask.frPyObjects(coco_annotations[i]["segmentation"],
                    self.window_size,
                    self.window_size,
                )
            elif self.dataset_type == 'relabel':
                rle = cocomask.frPyObjects([sum(coco_annotations[i]["roof"], [])],
                    self.window_size,
                    self.window_size,
                )
            elif self.dataset_type == 'refine':
                rle = cocomask.frPyObjects([coco_annotations[i]["segmentation1"]],
                    self.window_size,
                    self.window_size)
            else:
                raise ValueError("Invalid dataset type")
            m = cocomask.decode(rle).astype("float32")
            m = m.reshape((self.window_size, self.window_size))
            mask = mask + m.reshape((self.window_size, self.window_size))

        roof_vertices = [v for polygon in roof_gt_indices for v in polygon[:-1]]
        foot_vertices = [v for polygon in foot_gt_indices for v in polygon]

        roof_gt_permutation_matrix = np.zeros((self.corner_points, self.corner_points))
        num_vertices = 0
        for polygon in roof_gt_indices:  # take care of cases where gt_indices in empty
            n = len(polygon)
            num_vertices += n - 1
            # iterate through each vertex and its corresponding adjacent vertex
            for i in range(n - 1):
                v1 = polygon[i]
                v2 = polygon[(i + 1) % (n - 1)]

                roof_gt_permutation_matrix[roof_gt_index[tuple(v1)]][
                    roof_gt_index[tuple(v2)]
                ] = 1

        # 序号为num_vertices, self.corner_points的顶点认为是自连接点
        roof_gt_permutation_matrix[
            range(num_vertices, self.corner_points),
            range(num_vertices, self.corner_points),
        ] = 1

        rf_gt_permutation_matrix = np.zeros(
            (2 * self.corner_points, 2 * self.corner_points)
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                :num_vertices, self.corner_points : self.corner_points + num_vertices
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                self.corner_points : self.corner_points + num_vertices, :num_vertices
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                num_vertices : self.corner_points,
                num_vertices : self.corner_points,
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                self.corner_points + num_vertices :,
                self.corner_points + num_vertices :,
            ],
            1,
        )

        roof_corner_mask = torch.from_numpy(roof_corner_mask)
        foot_corner_mask = torch.from_numpy(foot_corner_mask)
        if self.transform:
            if random.randint(0, 1):
                transform = transforms.RandomVerticalFlip(p=1)
                image = transform(image)
                roof_corner_mask = transform(roof_corner_mask.unsqueeze(0)).squeeze(0)
                foot_corner_mask = transform(foot_corner_mask.unsqueeze(0)).squeeze(0)
            if random.randint(0, 1):
                transform = transforms.RandomHorizontalFlip(p=1)
                image = transform(image)
                roof_corner_mask = transform(roof_corner_mask.unsqueeze(0)).squeeze(0)
                foot_corner_mask = transform(foot_corner_mask.unsqueeze(0)).squeeze(0)

            data_transforms = [
                transforms.RandomRotation([0, 0]),
                transforms.RandomRotation([90, 90]),
                transforms.RandomRotation([180, 180]),
                transforms.RandomRotation([270, 270]),
            ]
            order = random.choice(list(range(len(data_transforms))))
            transform = data_transforms[order]
            image = transform(image)
            roof_corner_mask = transform(roof_corner_mask.unsqueeze(0)).squeeze(0)
            foot_corner_mask = transform(foot_corner_mask.unsqueeze(0)).squeeze(0)

        roof_corner_mask = self.dilation(roof_corner_mask)
        foot_corner_mask = self.dilation(foot_corner_mask)


        return (
            image,
            np.array(roof_vertices),
            roof_gt_index,
            torch.from_numpy(roof_gt_permutation_matrix).to(torch.float32),
            np.array(foot_vertices),
            foot_gt_index,
            # torch.from_numpy(rf_gt_permutation_matrix).to(torch.float32),
            rf_gt_permutation_matrix,
            torch.from_numpy(mask),
            roof_corner_mask,
            foot_corner_mask,
            torch.tensor(idx, dtype=torch.int64),
            # torch.tensor(num_vertices, dtype=torch.int64),
        )

def shuffle_all_graph_data_full(
    roof_gt_index,           # 只包含有效顶点的index
    foot_gt_index,
    roof_perm_matrix,        # (N, N)
    rf_perm_matrix,          # (2N, 2N)
    # rf_perm_matrix_dust,     # (N+1, N+1) 或 (2N+1, 2N+1)
    corner_points,
    seed=None
):
    """
    对全部顶点（包括填充节点）进行shuffle
    """
    if seed is not None:
        np.random.seed(seed)
    
    N = corner_points
    
    # ========== 关键修改：shuffle全部N个顶点 ==========
    perm_roof = np.random.permutation(N)
    perm_foot = np.random.permutation(N)
    
    inv_perm_roof = np.argsort(perm_roof)
    inv_perm_foot = np.argsort(perm_foot)

    # ========== 2. 变换Index字典（只变换有效顶点）==========
    # 填充节点没有gt_index，不需要处理
    roof_gt_index_shuffled = {}
    for (x, y), old_idx in roof_gt_index.items():
        old_idx = np.clip(old_idx, 0, N-1)
        new_idx = inv_perm_roof[old_idx]
        roof_gt_index_shuffled[(x, y)] = new_idx
    
    foot_gt_index_shuffled = {}
    for (x, y), old_idx in foot_gt_index.items():
        old_idx = np.clip(old_idx, 0, N-1)
        new_idx = inv_perm_foot[old_idx]
        foot_gt_index_shuffled[(x, y)] = new_idx
    
    # ========== 4. Shuffle Permutation矩阵（全部N×N）==========
    roof_perm_shuffled = roof_perm_matrix[perm_roof][:, perm_roof]
    
    # ========== 5. Shuffle RF矩阵（2N×2N）==========
    perm_2n = np.concatenate([perm_roof, perm_foot + N])
    rf_perm_shuffled = rf_perm_matrix[perm_2n][:, perm_2n]
    
    # # ========== 6. Shuffle Dustbin矩阵 ==========
    # # 行perm: roof顶点 (0:N) + dustbin行 (N)
    # perm_rows = np.zeros(N + 1, dtype=int)
    # perm_rows[:N] = perm_roof
    # perm_rows[N] = N  # dustbin行位置不变
    # # 列perm: foot顶点 (0:N) + dustbin列 (N)  
    # perm_cols = np.zeros(N + 1, dtype=int)
    # perm_cols[:N] = perm_foot
    # perm_cols[N] = N
    
    # rf_perm_dust_shuffled = rf_perm_matrix_dust[perm_rows][:, perm_cols]
    
    return {
        'roof_gt_index': roof_gt_index_shuffled,
        'foot_gt_index': foot_gt_index_shuffled,
        'roof_perm_matrix': roof_perm_shuffled,
        'rf_perm_matrix': rf_perm_shuffled,
        # 'rf_perm_matrix_dust': rf_perm_dust_shuffled,
        'perm_roof': perm_roof,      # 全部N个元素的perm
        'perm_foot': perm_foot,
        'inv_perm_roof': inv_perm_roof,
        'inv_perm_foot': inv_perm_foot,
    }



class build_dataset_aug(Dataset):

    def __init__(
        self,
        annotation_name,
        img_size=512,
        # cache_path="./datasets/hk",
        cache_path='./datasets/bonai',
        max_corner_points=512,
        transform=False,
        dilation_kernel = 5,
        exclude = None,
        dataset_type = None,
        add_noise = False,
        shuffle = False
    ):
        self.dataset_type = dataset_type
        self.dilation_kernel = dilation_kernel
        self.transform = transform
        self.cache_path = cache_path
        self.img_annotations = COCO(annotation_name)

        self.shuffle = shuffle
        self.add_noise = add_noise
        self.cat_id = self.img_annotations.getCatIds()
        self.img_ids = self.img_annotations.getImgIds(catIds=self.cat_id)
        if exclude is not None:
            self.file = open(exclude, "r")
            self.bad_images = [int(l.strip()) for l in self.file.readlines()]
            for v in self.bad_images:
                if v in self.img_ids:
                    self.img_ids.remove(v)
        # if exclude:
        #     with open('./datasets/bonai
        #         bad = [int(i) for i in f.readlines()]
        #     self.img_ids = [i for i in self.img_ids if i not in bad]
        self.window_size = img_size
        self.corner_points = max_corner_points

    def __len__(self):
        return len(self.img_ids)


    def dilation(self, mask):
        mask = (
            F.max_pool2d(
                mask.unsqueeze(0).unsqueeze(0),
                kernel_size=self.dilation_kernel,
                stride=1,
                padding=self.dilation_kernel // 2,
            )
            .squeeze(0)
            .squeeze(0)
        )
        return mask
    # def add_noise_to_vertices(self,vertices, noise_type="gaussian", scale=1):
    #     vertices = vertices.to(torch.float32)
    #     if noise_type == "gaussian":
    #         noise = torch.randn_like(vertices) * scale
    #     elif noise_type == "uniform":
    #         noise = (torch.rand_like(vertices) * 2 - 1) * scale  # (-scale, scale)
    #     else:
    #         raise ValueError(f"Unknown noise type: {noise_type}")
    #     return (vertices + noise).to(torch.int32)
    def add_noise_to_vertices(self, vertices, noise_type="gaussian", scale=1):
        # 确保输入是 np.array（若不是则转换，增强鲁棒性）
        # vertices = np.asarray(vertices, dtype=np.float32)
        
        # 生成对应类型噪声
        if noise_type == "gaussian":
            # np.random.randn 生成标准正态分布，形状和 vertices 一致
            noise = np.random.randn(*vertices.shape) * scale
        elif noise_type == "uniform":
            # np.random.rand 生成 [0,1) 均匀分布，对应原函数逻辑转换为 [-scale, scale)
            noise = (np.random.rand(*vertices.shape) * 2 - 1) * scale
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")
        
        # 添加噪声并转换为 int32（np.astype 对应 torch.to()，截断小数部分）
        noisy_vertices = (vertices + noise).astype(np.int32)
        
        return noisy_vertices
     

    def __getitem__(self, indx):
        idx = self.img_ids[indx]

        img = self.img_annotations.loadImgs(idx)[0]

        img_path = os.path.join(
            os.path.join(self.cache_path, "512images"), img["file_name"]
        )

        image = io.imread(img_path)
        # image = torch.from_numpy(image).to(torch.float32)
        # image = image.permute(2, 0, 1) / 255.0

        ann_ids = self.img_annotations.getAnnIds(imgIds=idx)
        coco_annotations = self.img_annotations.loadAnns(ann_ids)

        num_objs = len(coco_annotations)
        # random.shuffle(coco_annotations)  # 打乱顶点顺序

        roof_corner_mask = np.zeros((self.window_size, self.window_size))  ### 顶点mask
        foot_corner_mask = np.zeros((self.window_size, self.window_size))
        mask = np.zeros((self.window_size, self.window_size))

        roof_gt_index = {}
        foot_gt_index = {}
        r_k = 0
        f_k = 0
        roof_gt_indices = []
        foot_gt_indices = []

        for i in range(num_objs):  ### num_objs个多边形

            skip = False

            if self.dataset_type == 'raw':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["segmentation"][0]).reshape(-1,2), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["footprint_mask"]).reshape(-1,2), 1
                ).astype(int)

                if not is_clockwise(roof_corner_points):      
                    roof_corner_points = roof_corner_points[::-1]
                if not is_clockwise(foot_corner_points):      
                    foot_corner_points = foot_corner_points[::-1]
            elif self.dataset_type == 'relabel':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["roof"]), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["foot"]), 1
                ).astype(int)
            elif self.dataset_type == 'refine':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["segmentation1"]).reshape(-1,2), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["footprint1"]).reshape(-1,2), 1
                ).astype(int)
            else:
                raise ValueError("Invalid dataset type")
            if self.add_noise:
                roof_corner_points = self.add_noise_to_vertices(roof_corner_points, scale=3)
                foot_corner_points = self.add_noise_to_vertices(foot_corner_points, scale=3)
                roof_corner_points = np.clip(roof_corner_points, 0, self.window_size - 1)
                foot_corner_points = np.clip(foot_corner_points, 0, self.window_size - 1)
                roof_indices = clean_roof(roof_corner_points)
                foot_indices = clean_foot(foot_corner_points)
            else:
                roof_corner_points = np.clip(roof_corner_points, 0, self.window_size - 1)
                foot_corner_points = np.clip(foot_corner_points, 0, self.window_size - 1)
                roof_indices = clean_roof(roof_corner_points)
                foot_indices = clean_foot(foot_corner_points)




            if roof_indices.shape[0] - 1 < 3:  ### 有效的多边形顶点个数必须大于等于3
                continue
            if roof_indices.shape[0] + len(roof_gt_index) > self.corner_points:
                continue

            for x, y in roof_indices[:-1]:  # 排除具有相同点的多边形
                if (x, y) in roof_gt_index:
                    skip = True
                    break
            for x, y in foot_indices:  # 排除具有相同点的多边形
                if (x, y) in foot_gt_index:
                    skip = True
                    break

            if skip:
                continue

            for x, y in roof_indices[:-1]:
                roof_gt_index[(x, y)] = r_k
                r_k += 1
            for x, y in foot_indices:
                foot_gt_index[(x, y)] = f_k
                f_k += 1

            roof_corner_mask[roof_indices[:-1][:, 0], roof_indices[:-1][:, 1]] = (
                1  ### 顶点根据位置mask
            )
            foot_corner_mask[foot_indices[:, 0], foot_indices[:, 1]] = (
                1  ### 顶点根据位置mask
            )
            roof_gt_indices.append(roof_indices.tolist())
            foot_gt_indices.append(foot_indices.tolist())

            # 记录多边形掩膜
            # print(coco_annotations[i]["segmentation"])
            if self.dataset_type == 'raw':
                rle = cocomask.frPyObjects(coco_annotations[i]["segmentation"],
                    self.window_size,
                    self.window_size,
                )
            elif self.dataset_type == 'relabel':
                rle = cocomask.frPyObjects([sum(coco_annotations[i]["roof"], [])],
                    self.window_size,
                    self.window_size,
                )
            elif self.dataset_type == 'refine':
                rle = cocomask.frPyObjects([coco_annotations[i]["segmentation1"]],
                    self.window_size,
                    self.window_size)
            else:
                raise ValueError("Invalid dataset type")
            m = cocomask.decode(rle).astype("float32")
            m = m.reshape((self.window_size, self.window_size))
            mask = mask + m.reshape((self.window_size, self.window_size))

        roof_vertices = [v for polygon in roof_gt_indices for v in polygon[:-1]]
        foot_vertices = [v for polygon in foot_gt_indices for v in polygon]

        roof_gt_permutation_matrix = np.zeros((self.corner_points, self.corner_points))
        num_vertices = 0
        for polygon in roof_gt_indices:  # take care of cases where gt_indices in empty
            n = len(polygon)
            num_vertices += n - 1
            # iterate through each vertex and its corresponding adjacent vertex
            for i in range(n - 1):
                v1 = polygon[i]
                v2 = polygon[(i + 1) % (n - 1)]

                roof_gt_permutation_matrix[roof_gt_index[tuple(v1)]][
                    roof_gt_index[tuple(v2)]
                ] = 1

        # 序号为num_vertices, self.corner_points的顶点认为是自连接点
        roof_gt_permutation_matrix[
            range(num_vertices, self.corner_points),
            range(num_vertices, self.corner_points),
        ] = 1

        rf_gt_permutation_matrix = np.zeros(
            (2 * self.corner_points, 2 * self.corner_points)
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                :num_vertices, self.corner_points : self.corner_points + num_vertices
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                self.corner_points : self.corner_points + num_vertices, :num_vertices
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                num_vertices : self.corner_points,
                num_vertices : self.corner_points,
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                self.corner_points + num_vertices :,
                self.corner_points + num_vertices :,
            ],
            1,
        )

        
        roof_vertices = np.array(roof_vertices)
        foot_vertices = np.array(foot_vertices)
        
        

        
        for i in range(self.corner_points):
            row = roof_gt_permutation_matrix[i, :]
            col = roof_gt_permutation_matrix[:, i]
            if np.sum(row) == 0 or np.sum(col) == 0:
                roof_gt_permutation_matrix[i, i] = 1.0

        # # ==============================
        # # ✅ 随机打乱顶点顺序 + 同步打乱邻接矩阵（关键核心）
        if self.shuffle:
            result = shuffle_all_graph_data_full(
                                                roof_gt_index,           # 只包含有效顶点的index
                                                foot_gt_index,
                                                roof_gt_permutation_matrix,        # (N, N)
                                                rf_gt_permutation_matrix,          # (2N, 2N)
                                                # rf_gt_permutation_matrix_dust,     # (N+1, N+1) 或 (2N+1, 2N+1)
                                                self.corner_points
                                                )
            roof_gt_index = result['roof_gt_index']
            foot_gt_index = result['foot_gt_index']
            roof_gt_permutation_matrix = result['roof_perm_matrix']
            rf_gt_permutation_matrix = result['rf_perm_matrix']
            # rf_gt_permutation_matrix_dust = result['rf_perm_matrix_dust']
        # # ==============================
        # if len(roof_vertices) > 0:
        #     N = len(roof_vertices)
        #     perm = np.random.permutation(N)  # 只打乱前N个点

        #     # 1. 打乱顶点坐标
        #     roof_vertices = roof_vertices[perm]

        #     # 2. 只打乱前N个点的邻接关系，保持 512x512 维度不变（关键！）
        #     sub_adj = roof_gt_permutation_matrix[:N, :N][perm][:, perm]
        #     roof_gt_permutation_matrix[:N, :N] = sub_adj  # 放回原位

        #     # 3. 同步更新 roof_gt_index
        #     new_roof_gt_index = {}
        #     for new_idx, old_idx in enumerate(perm):
        #         y, x = roof_vertices[new_idx]
        #         new_roof_gt_index[(int(y), int(x))] = new_idx
        #     roof_gt_index = new_roof_gt_index

        masks = [mask, roof_corner_mask, foot_corner_mask]

        

        if self.transform:
            # print(image)
            # print(masks)
            # print(roof_vertices)
            
            r_f_vertices =np.vstack((roof_vertices, foot_vertices))
            # print(f"【排查信息】当前样本索引indx: {indx}, 图片ID: {idx}")
            # print(f"【排查信息】屋顶顶点数: {len(roof_vertices)}, 底部顶点数: {len(foot_vertices)}, 合并后总顶点数: {len(r_f_vertices)}")
            augmentations = self.transform(image=image, masks = masks,  keypoints=r_f_vertices)
            image = augmentations['image']
            mask = augmentations['masks'][0]
            roof_corner_mask = augmentations['masks'][1]
            foot_corner_mask = augmentations['masks'][2]

            transform_vertices = augmentations['keypoints']
            transform_vertices = [[int(x[0]), int(x[1])] for x in  transform_vertices]
            r_f_vertices1 = np.array(transform_vertices)
            roof_vertices1 = r_f_vertices1[:len(roof_vertices)]
            # print("roof_vertices",roof_vertices)
            foot_vertices1 = r_f_vertices1[len(roof_vertices):]
            transform_map_roof = {}
            transform_map_foot = {}
            transform_roof_index = {}
            transform_foot_index = {}
            for (x,y),(u,v) in zip(roof_vertices, roof_vertices1):
                transform_map_roof[(x,y)] = (u,v)
            for i ,(x,y) in enumerate(roof_vertices):   
                transform_roof_index[transform_map_roof[(x,y)]] = roof_gt_index[(x, y)]
            roof_gt_index = transform_roof_index
            for (x,y),(u,v) in zip(foot_vertices, foot_vertices1):
                transform_map_foot[(x,y)] = (u,v)
            for i ,(x,y) in enumerate(foot_vertices):   
                transform_foot_index[transform_map_foot[(x,y)]] = foot_gt_index[(x, y)]
            foot_gt_index = transform_foot_index

            roof_vertices = roof_vertices1
            foot_vertices = foot_vertices1
            
            # print(len(roof_vertices))
           
            ##  gt_index没改完
            
        # else:
            # image1 = image.astype(np.float32)  
        image = image.astype(np.float32) / 255.0
               

        image = torch.from_numpy(image).to(torch.float32)
        image = image.permute(2, 0, 1) 
        # image1 = torch.from_numpy(image1).to(torch.float32)
        # image1 = image1.permute(2, 0, 1) 
        roof_corner_mask = torch.from_numpy(roof_corner_mask)
        foot_corner_mask = torch.from_numpy(foot_corner_mask)

        return (
            image,
            roof_vertices,
            roof_gt_index,
            torch.from_numpy(roof_gt_permutation_matrix).to(torch.float32),
            foot_vertices,
            foot_gt_index,
            torch.from_numpy(rf_gt_permutation_matrix).to(torch.float32),
            # rf_gt_permutation_matrix,
            torch.from_numpy(mask),
            roof_corner_mask,
            foot_corner_mask,
            torch.tensor(idx, dtype=torch.int64),
            # image1
            # torch.tensor(num_vertices, dtype=torch.int64),
        )

class build_dataset_aug1(Dataset):

    def __init__(
        self,
        annotation_name,
        img_size=512,
        # cache_path="./datasets/hk",
        cache_path='./datasets/bonai',
        max_corner_points=512,
        transform=False,
        dilation_kernel = 5,
        exclude = None,
        dataset_type = None
    ):
        self.dataset_type = dataset_type
        self.dilation_kernel = dilation_kernel
        self.transform = transform
        self.cache_path = cache_path
        self.img_annotations = COCO(annotation_name)

        self.cat_id = self.img_annotations.getCatIds()
        self.img_ids = self.img_annotations.getImgIds(catIds=self.cat_id)
        if exclude is not None:
            self.file = open(exclude, "r")
            self.bad_images = [int(l.strip()) for l in self.file.readlines()]
            for v in self.bad_images:
                if v in self.img_ids:
                    self.img_ids.remove(v)
        # if exclude:
        #     with open('./datasets/bonai
        #         bad = [int(i) for i in f.readlines()]
        #     self.img_ids = [i for i in self.img_ids if i not in bad]
        self.window_size = img_size
        self.corner_points = max_corner_points

    def __len__(self):
        return len(self.img_ids)


    def dilation(self, mask):
        mask = (
            F.max_pool2d(
                mask.unsqueeze(0).unsqueeze(0),
                kernel_size=self.dilation_kernel,
                stride=1,
                padding=self.dilation_kernel // 2,
            )
            .squeeze(0)
            .squeeze(0)
        )
        return mask
    # def add_noise_to_vertices(self,vertices, noise_type="gaussian", scale=1):
    #     vertices = vertices.to(torch.float32)
    #     if noise_type == "gaussian":
    #         noise = torch.randn_like(vertices) * scale
    #     elif noise_type == "uniform":
    #         noise = (torch.rand_like(vertices) * 2 - 1) * scale  # (-scale, scale)
    #     else:
    #         raise ValueError(f"Unknown noise type: {noise_type}")
    #     return (vertices + noise).to(torch.int32)
    def add_noise_to_vertices(self, vertices, noise_type="gaussian", scale=1):
        # 确保输入是 np.array（若不是则转换，增强鲁棒性）
        # vertices = np.asarray(vertices, dtype=np.float32)
        
        # 生成对应类型噪声
        if noise_type == "gaussian":
            # np.random.randn 生成标准正态分布，形状和 vertices 一致
            noise = np.random.randn(*vertices.shape) * scale
        elif noise_type == "uniform":
            # np.random.rand 生成 [0,1) 均匀分布，对应原函数逻辑转换为 [-scale, scale)
            noise = (np.random.rand(*vertices.shape) * 2 - 1) * scale
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")
        
        # 添加噪声并转换为 int32（np.astype 对应 torch.to()，截断小数部分）
        noisy_vertices = (vertices + noise).astype(np.int32)
        
        return noisy_vertices
     

    def __getitem__(self, indx):
        idx = self.img_ids[indx]

        img = self.img_annotations.loadImgs(idx)[0]

        img_path = os.path.join(
            os.path.join(self.cache_path, "512images"), img["file_name"]
        )

        image = io.imread(img_path)
        # image = torch.from_numpy(image).to(torch.float32)
        # image = image.permute(2, 0, 1) / 255.0

        ann_ids = self.img_annotations.getAnnIds(imgIds=idx)
        coco_annotations = self.img_annotations.loadAnns(ann_ids)

        num_objs = len(coco_annotations)
        random.shuffle(coco_annotations)  # 打乱顶点顺序

        roof_corner_mask = np.zeros((self.window_size, self.window_size))  ### 顶点mask
        foot_corner_mask = np.zeros((self.window_size, self.window_size))
        mask = np.zeros((self.window_size, self.window_size))

        roof_gt_index = {}
        foot_gt_index = {}
        r_k = 0
        f_k = 0
        roof_gt_indices = []
        foot_gt_indices = []

        for i in range(num_objs):  ### num_objs个多边形

            skip = False

            if self.dataset_type == 'raw':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["segmentation"][0]).reshape(-1,2), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["footprint_mask"]).reshape(-1,2), 1
                ).astype(int)

                if not is_clockwise(roof_corner_points):      
                    roof_corner_points = roof_corner_points[::-1]
                if not is_clockwise(foot_corner_points):      
                    foot_corner_points = foot_corner_points[::-1]
            elif self.dataset_type == 'relabel':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["roof"]), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["foot"]), 1
                ).astype(int)
            elif self.dataset_type == 'refine':
                roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["segmentation1"]).reshape(-1,2), 1
                ).astype(int)

                foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["footprint1"]).reshape(-1,2), 1
                ).astype(int)
            else:
                raise ValueError("Invalid dataset type")

            # roof_corner_points = self.add_noise_to_vertices(roof_corner_points, scale=5)
            # foot_corner_points = self.add_noise_to_vertices(foot_corner_points, scale=5)
            roof_corner_points = np.clip(roof_corner_points, 0, self.window_size - 1)
            foot_corner_points = np.clip(foot_corner_points, 0, self.window_size - 1)
            roof_indices = clean_roof(roof_corner_points)
            foot_indices = clean_foot(foot_corner_points)



            if roof_indices.shape[0] - 1 < 3:  ### 有效的多边形顶点个数必须大于等于3
                continue
            if roof_indices.shape[0] + len(roof_gt_index) > self.corner_points:
                continue

            for x, y in roof_indices[:-1]:  # 排除具有相同点的多边形
                if (x, y) in roof_gt_index:
                    skip = True
                    break
            for x, y in foot_indices:  # 排除具有相同点的多边形
                if (x, y) in foot_gt_index:
                    skip = True
                    break

            if skip:
                continue

            for x, y in roof_indices[:-1]:
                roof_gt_index[(x, y)] = r_k
                r_k += 1
            for x, y in foot_indices:
                foot_gt_index[(x, y)] = f_k
                f_k += 1

            roof_corner_mask[roof_indices[:-1][:, 0], roof_indices[:-1][:, 1]] = (
                1  ### 顶点根据位置mask
            )
            foot_corner_mask[foot_indices[:, 0], foot_indices[:, 1]] = (
                1  ### 顶点根据位置mask
            )
            roof_gt_indices.append(roof_indices.tolist())
            foot_gt_indices.append(foot_indices.tolist())

            # 记录多边形掩膜
            # print(coco_annotations[i]["segmentation"])
            if self.dataset_type == 'raw':
                rle = cocomask.frPyObjects(coco_annotations[i]["segmentation"],
                    self.window_size,
                    self.window_size,
                )
            elif self.dataset_type == 'relabel':
                rle = cocomask.frPyObjects([sum(coco_annotations[i]["roof"], [])],
                    self.window_size,
                    self.window_size,
                )
            elif self.dataset_type == 'refine':
                rle = cocomask.frPyObjects([coco_annotations[i]["segmentation1"]],
                    self.window_size,
                    self.window_size)
            else:
                raise ValueError("Invalid dataset type")
            m = cocomask.decode(rle).astype("float32")
            m = m.reshape((self.window_size, self.window_size))
            mask = mask + m.reshape((self.window_size, self.window_size))

        roof_vertices = [v for polygon in roof_gt_indices for v in polygon[:-1]]
        foot_vertices = [v for polygon in foot_gt_indices for v in polygon]

        roof_gt_permutation_matrix = np.zeros((self.corner_points, self.corner_points))
        num_vertices = 0
        for polygon in roof_gt_indices:  # take care of cases where gt_indices in empty
            n = len(polygon)
            num_vertices += n - 1
            # iterate through each vertex and its corresponding adjacent vertex
            for i in range(n - 1):
                v1 = polygon[i]
                v2 = polygon[(i + 1) % (n - 1)]

                roof_gt_permutation_matrix[roof_gt_index[tuple(v1)]][
                    roof_gt_index[tuple(v2)]
                ] = 1

        # 序号为num_vertices, self.corner_points的顶点认为是自连接点
        roof_gt_permutation_matrix[
            range(num_vertices, self.corner_points),
            range(num_vertices, self.corner_points),
        ] = 1

        rf_gt_permutation_matrix = np.zeros(
            (2 * self.corner_points, 2 * self.corner_points)
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                :num_vertices, self.corner_points : self.corner_points + num_vertices
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                self.corner_points : self.corner_points + num_vertices, :num_vertices
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                num_vertices : self.corner_points,
                num_vertices : self.corner_points,
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                self.corner_points + num_vertices :,
                self.corner_points + num_vertices :,
            ],
            1,
        )

        
        roof_vertices = np.array(roof_vertices)
        foot_vertices = np.array(foot_vertices)
        

        # if self.transform:
        #     # 归一化到 [-1, 1]
        #     roof_vertices_norm = torch.from_numpy(roof_vertices) 
        #     roof_vertices_norm = self.add_noise_to_vertices(roof_vertices_norm, noise_type="gaussian", scale=2)
        #     roof_vertices_norm = torch.clamp(roof_vertices_norm, 0, self.window_size-1) / (self.window_size - 1) * 2 - 1  


        #     foot_vertices_norm = torch.from_numpy(foot_vertices)
        #     foot_vertices_norm = self.add_noise_to_vertices(foot_vertices_norm, noise_type="gaussian", scale=2)
        #     foot_vertices_norm = torch.clamp(foot_vertices_norm, 0, self.window_size-1) / (self.window_size - 1) * 2 - 1  


        #     if random.randint(0, 1):
        #         transform = transforms.RandomVerticalFlip(p=1.0)
        #         image = transform(image)
        #         roof_corner_mask = transform(roof_corner_mask.unsqueeze(0)).squeeze(0)
        #         foot_corner_mask = transform(foot_corner_mask.unsqueeze(0)).squeeze(0)
        #         roof_vertices_norm[:, 0] *= -1  # Y坐标翻转 (垂直翻转)
        #         foot_vertices_norm[:, 0] *= -1
        #     if random.randint(0, 1):
        #         transform = transforms.RandomHorizontalFlip(p=1)
        #         image = transform(image)
        #         roof_corner_mask = transform(roof_corner_mask.unsqueeze(0)).squeeze(0)
        #         foot_corner_mask = transform(foot_corner_mask.unsqueeze(0)).squeeze(0)
        #         roof_vertices_norm[:, 1] *= -1  # X坐标翻转 (水平翻转)
        #         foot_vertices_norm[:, 1] *= -1

        #     data_transforms = [
        #         transforms.RandomRotation([0, 0]),
        #         transforms.RandomRotation([90, 90]),
        #         transforms.RandomRotation([180, 180]),
        #         transforms.RandomRotation([270, 270]),
        #     ]
        #     order = random.choice(list(range(len(data_transforms))))
        #     transform = data_transforms[order]
        #     angle = transform.degrees[0]
        #     if angle != 0:
        #         image = transform(image)
        #         roof_corner_mask = transform(roof_corner_mask.unsqueeze(0)).squeeze(0)
        #         foot_corner_mask = transform(foot_corner_mask.unsqueeze(0)).squeeze(0)

        #         # 顶点旋转（需手动计算旋转矩阵）
        #         theta = torch.tensor(angle * math.pi / 180)  # 弧度制
        #         rot_matrix = torch.tensor([
        #             [torch.cos(theta), torch.sin(theta)],
        #             [-torch.sin(theta), torch.cos(theta)]
        #         ])
        #         roof_vertices_norm = torch.mm(roof_vertices_norm, rot_matrix)  # 矩阵乘法实现旋转
        #         foot_vertices_norm = torch.mm(foot_vertices_norm, rot_matrix)
        #     roof_vertices_norm = ((roof_vertices_norm + 1) / 2 * (self.window_size - 1)).round().long().numpy()
        #     foot_vertices_norm = ((foot_vertices_norm + 1) / 2 * (self.window_size - 1)).round().long().numpy()

        #     roof_transform_map = {}
        #     foot_transform_map = {}
        #     roof_transform_index = {}
        #     foot_transform_index = {}
            
        #     for (x,y),(u,v) in zip(roof_vertices, roof_vertices_norm):
        #         roof_transform_map[(x,y)] = (u,v)
        #     for (x,y),(u,v) in zip(foot_vertices, foot_vertices_norm):
        #         foot_transform_map[(x,y)] = (u,v)
        #     for i, (x,y) in enumerate(roof_vertices):
        #         roof_transform_index[roof_transform_map[(x,y)]] = roof_gt_index[(x, y)]
        #     for i, (x,y) in enumerate(foot_vertices):
        #         foot_transform_index[foot_transform_map[(x,y)]] = foot_gt_index[(x, y)]
            

        #     roof_vertices = roof_vertices_norm
        #     foot_vertices = foot_vertices_norm
        #     roof_gt_index = roof_transform_index
        #     foot_gt_index = foot_transform_index

        # roof_corner_mask = self.dilation(roof_corner_mask)
        # foot_corner_mask = self.dilation(foot_corner_mask)
        for i in range(self.corner_points):
            row = roof_gt_permutation_matrix[i, :]
            col = roof_gt_permutation_matrix[:, i]
            if np.sum(row) == 0 or np.sum(col) == 0:
                roof_gt_permutation_matrix[i, i] = 1.0

        masks = [mask, roof_corner_mask, foot_corner_mask]

        # if self.transform:
        #     # print(image)
        #     # print(masks)
        #     # print(roof_vertices)
        #     augmentations = self.transform(image=image, masks = masks,  keypoints=roof_vertices)
        #     image = augmentations['image']
        #     mask = augmentations['masks'][0]
        #     roof_corner_mask = augmentations['masks'][1]

        #     transform_vertices = augmentations['keypoints']
        #     transform_vertices = [[int(x[0]), int(x[1])] for x in  transform_vertices]
        #     transform_map = {}
        #     tranform_index = {}
        #     for (x,y),(u,v) in zip(roof_vertices, transform_vertices):
        #         transform_map[(x,y)] = (u,v)
        #     for i ,(x,y) in enumerate(roof_vertices):   
        #         tranform_index[transform_map[(x,y)]] = roof_gt_index[(x, y)]
        #     roof_gt_index = tranform_index
        #     roof_vertices = np.array(transform_vertices)
        # else:
        #     image = image.astype(np.float32) / 255.0
        # def re_dict(transform_dict,roof_dict,foot_dict):
        #     value_to_source = {}
        #     for v in roof_dict.values():
        #         value_to_source[v] = "dict1"
        #     for v in foot_dict.values():
        #         value_to_source[v] = "dict2"

        #     # 还原两个旋转后的小字典
        #     roof_dict1 = {}
        #     foot_dict2 = {}

        #     for k, v in transform_dict.items():
        #         if value_to_source[v] == "dict1":
        #             roof_dict1[k] = v
        #         else:
        #             foot_dict2[k] = v
        #     return roof_dict1,foot_dict2

        if self.transform:
            # print(image)
            # print(masks)
            # print(roof_vertices)
            
            r_f_vertices =np.vstack((roof_vertices, foot_vertices))
            # print(f"【排查信息】当前样本索引indx: {indx}, 图片ID: {idx}")
            # print(f"【排查信息】屋顶顶点数: {len(roof_vertices)}, 底部顶点数: {len(foot_vertices)}, 合并后总顶点数: {len(r_f_vertices)}")
            augmentations = self.transform(image=image, masks = masks,  keypoints=r_f_vertices)
            image = augmentations['image']
            mask = augmentations['masks'][0]
            roof_corner_mask = augmentations['masks'][1]
            foot_corner_mask = augmentations['masks'][2]

            transform_vertices = augmentations['keypoints']
            transform_vertices = [[int(x[0]), int(x[1])] for x in  transform_vertices]
            r_f_vertices1 = np.array(transform_vertices)
            roof_vertices1 = r_f_vertices1[:len(roof_vertices)]
            # print("roof_vertices",roof_vertices)
            foot_vertices1 = r_f_vertices1[len(roof_vertices):]
            transform_map_roof = {}
            transform_map_foot = {}
            transform_roof_index = {}
            transform_foot_index = {}
            for (x,y),(u,v) in zip(roof_vertices, roof_vertices1):
                transform_map_roof[(x,y)] = (u,v)
            for i ,(x,y) in enumerate(roof_vertices):   
                transform_roof_index[transform_map_roof[(x,y)]] = roof_gt_index[(x, y)]
            roof_gt_index = transform_roof_index
            for (x,y),(u,v) in zip(foot_vertices, foot_vertices1):
                transform_map_foot[(x,y)] = (u,v)
            for i ,(x,y) in enumerate(foot_vertices):   
                transform_foot_index[transform_map_foot[(x,y)]] = foot_gt_index[(x, y)]
            foot_gt_index = transform_foot_index

            roof_vertices = roof_vertices1
            foot_vertices = foot_vertices1
            
            # print(len(roof_vertices))
           
            ##  gt_index没改完
            
        # else:
        image = image.astype(np.float32) / 255.0    

        image = torch.from_numpy(image).to(torch.float32)
        image = image.permute(2, 0, 1) 
        roof_corner_mask = torch.from_numpy(roof_corner_mask)
        foot_corner_mask = torch.from_numpy(foot_corner_mask)

        return (
            image,
            roof_vertices,
            roof_gt_index,
            torch.from_numpy(roof_gt_permutation_matrix).to(torch.float32),
            foot_vertices,
            foot_gt_index,
            torch.from_numpy(rf_gt_permutation_matrix).to(torch.float32),
            # rf_gt_permutation_matrix,
            torch.from_numpy(mask),
            roof_corner_mask,
            foot_corner_mask,
            torch.tensor(idx, dtype=torch.int64),
            # torch.tensor(num_vertices, dtype=torch.int64),
        )

def visualize_original_vs_noisy_corners(num_samples=8, save_dir="vis_original_vs_noisy"):
    os.makedirs(save_dir, exist_ok=True)

    # ======================
    # 1. 先创建【无增强、无噪声】的数据集，用于读取原始GT
    # ======================
    dataset_clean = build_dataset_aug1(
        annotation_name="./datasets/bonai/coco/bonai_test_annotation_512_final.json",
        img_size=512,
        cache_path="./datasets/bonai",
        max_corner_points=512,
        transform=False,
        dataset_type="raw",
    )

    # ======================
    # 2. 创建【带旋转增强 + 带噪声】的数据集（你现在的版本）
    # ======================
    tranform = A.Compose(
        [
            A.RandomRotate90(p=1.),
            # A.RandomBrightnessContrast(p=0.5),
            # A.ColorJitter(),
            # A.ToGray(p=0.4),
            # A.GaussNoise(),
            A.Normalize(
                mean=[0.0, 0.0, 0.0],
                std=[1.0, 1.0, 1.0],
                max_pixel_value=255.0
            )
        ],
        keypoint_params=A.KeypointParams(format='yx', remove_invisible=False)
    )
    dataset_aug = build_dataset_aug(
        annotation_name="./datasets/bonai/coco/bonai_test_annotation_512_final.json",
        img_size=512,
        cache_path="./datasets/bonai",
        max_corner_points=512,
        transform=tranform,  # 开启旋转增强
        dataset_type="raw",
    )

    # 随机选图
    indices = np.random.choice(len(dataset_clean), num_samples, replace=False)

    for idx in indices:
        # ==============================================
        # 读取 原始GT（无噪声、无增强）
        # ==============================================
        data_clean = dataset_clean[idx]
        image_clean, roof_clean, _, _, foot_clean, _, _, mask_clean, _, _, img_idx = data_clean

        # ==============================================
        # 读取 扰动+增强后的数据
        # ==============================================
        data_aug = dataset_aug[idx]
        image_aug, roof_noisy, _, _, foot_noisy, _, _, _, _, _, _ = data_aug

        # 转numpy画图
        img_np = image_aug.permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * 255).astype(np.uint8)

        # ==============================================
        # 只画：原始点 vs 扰动点
        # ==============================================
        plt.figure(figsize=(10, 10))
        plt.imshow(img_np)

        # 原始GT：红色
        if len(roof_clean) > 0:
            plt.scatter(roof_clean[:, 1], roof_clean[:, 0], c="red", s=20, label="Original Roof")
        # if len(foot_clean) > 0:
        #     plt.scatter(foot_clean[:, 1], foot_clean[:, 0], c="red", s=20, label="Original Foot")

        # 扰动后：蓝色
        if len(roof_noisy) > 0:
            plt.scatter(roof_noisy[:, 1], roof_noisy[:, 0], c="blue", s=12, label="Noisy Roof")
        # if len(foot_noisy) > 0:
        #     plt.scatter(foot_noisy[:, 1], foot_noisy[:, 0], c="blue", s=12, label="Noisy Foot")

        plt.title(f"Image {img_idx}\nRed=Original | Blue=Noisy")
        plt.legend()
        plt.axis("off")

        save_path = os.path.join(save_dir, f"img_{img_idx}.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"✅ 已保存：{save_path}")
def visualize_original_vs_noisy_separate(
    num_samples=8,
    save_dir="vis_separate"
):
    os.makedirs(save_dir, exist_ok=True)

    # ======================
    # 1. 原始数据集：无增强、无噪声
    # ======================
    dataset_clean = build_dataset_aug1(
        annotation_name="./datasets/bonai/coco/bonai_test_annotation_512_final.json",
        img_size=512,
        cache_path="./datasets/bonai",
        max_corner_points=512,
        transform=False,
        dataset_type="raw",
    )

    # ======================
    # 2. 增强数据集：旋转 + 顶点噪声
    # ======================
    transform = A.Compose(
        [
            A.RandomRotate90(p=1.0),
            A.Normalize(mean=[0.0,0.0,0.0], std=[1.0,1.0,1.0], max_pixel_value=255.0)
        ],
        keypoint_params=A.KeypointParams(format='yx', remove_invisible=False)
    )

    dataset_aug = build_dataset_aug(
        annotation_name="./datasets/bonai/coco/bonai_test_annotation_512_final.json",
        img_size=512,
        cache_path="./datasets/bonai",
        max_corner_points=512,
        transform=transform,
        dataset_type="raw",
    )

    # 随机选图
    indices = np.random.choice(len(dataset_clean), num_samples, replace=False)

    for idx in indices:
        # ==========================================
        # 读取 原始数据（无旋转、无扰动）
        # ==========================================
        data_clean = dataset_clean[idx]
        image_clean, roof_clean, _, _, foot_clean, _, _, mask_clean, _, _, img_idx = data_clean

        img_clean_np = image_clean.permute(1, 2, 0).cpu().numpy()
        img_clean_np = (img_clean_np * 255).astype(np.uint8)

        # ==========================================
        # 读取 扰动+旋转后数据
        # ==========================================
        data_aug = dataset_aug[idx]
        image_aug, roof_noisy, _, _, foot_noisy, _, _, _, _, _, _ = data_aug

        img_aug_np = image_aug.permute(1, 2, 0).cpu().numpy()
        img_aug_np = (img_aug_np * 255).astype(np.uint8)

        # ==========================================
        # 图1：只画 原始顶点（无旋转）
        # ==========================================
        plt.figure(figsize=(10, 10))
        plt.imshow(img_clean_np)
        if len(roof_clean) > 0:
            plt.scatter(roof_clean[:, 1], roof_clean[:, 0], c="red", s=25, label="Original Roof")
        plt.title(f"Image {img_idx} - ORIGINAL (No Aug)")
        plt.legend()
        plt.axis("off")
        plt.savefig(os.path.join(save_dir, f"img_{img_idx}_original.png"), bbox_inches="tight")
        plt.close()

        # ==========================================
        # 图2：只画 扰动+旋转后顶点
        # ==========================================
        plt.figure(figsize=(10, 10))
        plt.imshow(img_aug_np)
        if len(roof_noisy) > 0:
            plt.scatter(roof_noisy[:, 1], roof_noisy[:, 0], c="blue", s=25, label="Noisy + Rotated Roof")
        plt.title(f"Image {img_idx} - NOISY + ROTATED")
        plt.legend()
        plt.axis("off")
        plt.savefig(os.path.join(save_dir, f"img_{img_idx}_noisy_rotated.png"), bbox_inches="tight")
        plt.close()

        print(f"✅ 保存完成：img_{img_idx}")

if __name__ == "__main__":
    # 画 8 张图
    # visualize_original_vs_noisy_separate(num_samples=8)
#     visualize_build_dataset_aug_transform(
#     annotation_name="./datasets/bonai/coco/bonai_test_annotation_512_final.json",
#     cache_path="./datasets/bonai",
#     dataset_type="raw",
#     sample_index=1,
#     save_path="./outputs/debug/tmp/aug_vis.png",   # 不写就直接 plt.show()
# )
    transform = A.Compose(
    [
        A.RandomRotate90(p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
    ],
    keypoint_params=A.KeypointParams(format="yx", remove_invisible=False),
)
    visualize_build_dataset_aug_points(
    annotation_name="./datasets/bonai/coco/bonai_test_annotation_512_final.json",
    cache_path="./datasets/bonai",
    dataset_type="raw",
    sample_indices=[0, 1, 2, 3],
    radius=10,
    transform=transform,
    save_path="./outputs/debug/label_points.png",
)
    
# if __name__ == '__main__':
#     import albumentations as A
#     import matplotlib.pyplot as plt
#     import cv2

#     torch.set_printoptions(profile="full")
#     tranform = A.Compose(
#         [
#             A.RandomRotate90(p=1.),
#             # A.RandomBrightnessContrast(p=0.5),
#             # A.ColorJitter(),
#             # A.ToGray(p=0.4),
#             # A.GaussNoise(),
#             A.Normalize(
#                 mean=[0.0, 0.0, 0.0],
#                 std=[1.0, 1.0, 1.0],
#                 max_pixel_value=255.0
#             )
#         ],
#         keypoint_params=A.KeypointParams(format='yx', remove_invisible=False)
#     )
#     dataset = build_dataset_aug(
#         annotation_name="./datasets/bonai/coco/refine2_update4_329_random_test_building_512.json",
#         # exclude_images_path=None,
#         max_corner_points=512,
#         img_size=512,
#         # prediction=False,
#         # prediction_file_path=None,
#         # load_type="val",
#         # cache_data=True,
#         cache_path="./datasets/bonai",
#         transform=tranform,
#         dataset_type='refine'
#     )

#     data = dataset.__getitem__(100)
#     # print("Image shape:", data[0].shape)
#     # print("Image :", data[0])
#     # print("Permutation matrix shape:", data[1].shape)
#     # print("Vertices shape:", data[2].shape)
#     # print("Corner mask shape:", data[4].shape)
#     # print("Mask shape:", data[5].shape)
#     # print("Image ID:", data[6].item())
#     # print(data[2],data[3])

#     aug_type = 'all_aug3'
#     # aug_type = 'raw'
#     img = data[0].permute(1,2,0).numpy()


#     # perm+vertices
#     plt.imshow(img)
#     roof_vertices = data[1]
#     foot_vertices = data[4]
#     print('vertices', roof_vertices.shape)
#     print('foot_vertices', foot_vertices.shape)
#     # plt.scatter(vertices[:, 1], vertices[:, 0], c='r', s=1)
#     p = data[6].numpy()
#     print('p', p.shape)
#     np.fill_diagonal(p, 0)
#     index_x, index_y = np.where(p == 1)
#     print('index_x', index_x, index_x.shape)
#     print('index_y', index_y, index_y.shape)


#     for i in range(len(index_x)//2):
#         plt.plot([roof_vertices[index_x[i], 1], foot_vertices[index_y[i]-512, 1]], [roof_vertices[index_x[i], 0], foot_vertices[index_y[i]-512, 0]], c='y', linewidth=0.5)
       
#     plt.title(f'{aug_type}_image')
#     plt.savefig(f"./perm+vertices/test_{aug_type}.png", dpi=120)
#     plt.close()


#     ## corner_mask
#     # plt.imshow(img)
#     # corner_mask = data[8].numpy()
#     # print('mask',corner_mask.sum())
#     # index_x, index_y = np.where(corner_mask == 1)
#     # plt.scatter(index_y, index_x, c='r', s=1)
#     # plt.title(f'{aug_type}_image')
#     # plt.savefig(f"./corner_mask/test_{aug_type}.png", dpi=120)
#     # plt.close()

#     ## index
#     plt.imshow(img)
#     index = data[5]
#     print('index', len(index))
#     for key, value in index.items():
#         plt.scatter([key[1]], [key[0]], c='r', s=1)
#     plt.title(f'{aug_type}_image')
#     plt.savefig(f"./index/test_{aug_type}.png", dpi=120)
#     plt.close()

#     ## building_mask
#     # plt.imshow(img)
#     # mask = data[7].numpy()
#     # plt.imshow(mask, cmap='gray')
#     # plt.title(f'{aug_type}_image')
#     # plt.savefig(f"./building_mask/test_{aug_type}.png", dpi=120)
