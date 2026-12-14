import os
import random

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as cocomask
from pycocotools.coco import COCO
from skimage import io
from torch.utils.data import Dataset

from data.graph_dataset_base import (
    clean_foot,
    clean_roof,
    collate_fn,
    draw_gaussian,
    shuffle_all_graph_data_full,
)


class GraphGeometryDatasetBase(Dataset):
    """V4 dataset with transformed per-building geometry for pseudo labels.

    This dataset keeps the original V2/V3 return layout and appends one
    extra metadata dictionary per sample. The metadata contains transformed
    building-wise roof / footprint polygons and offsets so the trainer can
    build online pseudo labels after the model predicts points.
    """

    MEAN = np.array([0, 0, 0], dtype=np.float32)
    STD = np.array([1, 1, 1], dtype=np.float32)
    MAX_PIXEL_VALUE = 255.0
    def __init__(
        self,
        annotation_name,
        img_size,
        cache_path,
        max_corner_points,
        dilation_kernel,
        gaussian_sigma=3.0,
        transform=False,
        exclude=None,
        shuffle=False,
    ):
        self.dilation_kernel = dilation_kernel
        self.gaussian_sigma = gaussian_sigma
        self.transform = transform
        self.cache_path = cache_path
        self.shuffle = shuffle
        self.img_annotations = COCO(annotation_name)

        self.cat_id = self.img_annotations.getCatIds()
        self.img_ids = self.img_annotations.getImgIds(catIds=self.cat_id)
        if exclude:
            with open(exclude, "r") as f:
                bad = [int(i) for i in f.readlines()]
            self.img_ids = [i for i in self.img_ids if i not in bad]

        self.window_size = img_size
        self.corner_points = max_corner_points

        if self.transform:
            self.get_transforme()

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

    def get_transforme(self):
        self.data_transform = A.Compose(
            [
                # A.RandomRotate90(p=1),
                A.RandomRotate90(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.03,
                    scale_limit=0.10,
                    rotate_limit=20,
                    border_mode=cv2.BORDER_REFLECT_101,
                    interpolation=cv2.INTER_LINEAR,
                    p=0.7,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, contrast_limit=0.2, p=0.4
                ),
                A.GaussNoise(var_limit=(10.0, 60.0), p=0.25),
                A.HueSaturationValue(
                    hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.25
                ),
                # A.HorizontalFlip(p=0.5),
                # A.VerticalFlip(p=0.5),
                # A.ShiftScaleRotate(
                #     shift_limit=0.02,
                #     scale_limit=0.05,
                #     rotate_limit=15,
                #     border_mode=0,
                #     p=0.4,
                # ),
                # A.RandomBrightnessContrast(
                #     brightness_limit=0.15,
                #     contrast_limit=0.15,
                #     p=0.3,
                # ),
                # A.GaussNoise(std_range=(0.01, 0.03), p=0.2),
                # A.Normalize(
                #     mean=[0.0, 0.0, 0.0],
                #     std=[1.0, 1.0, 1.0],
                #     max_pixel_value=255.0,
                # ),
            ],
            keypoint_params=A.KeypointParams(format="yx", remove_invisible=False),
        )

    def preprocess_sam(self, image):
        """
        手动应用与 Albumentations Normalize 完全一致的预处理。
        输入: uint8 RGB, [H, W, 3], 0-255
        输出: float32, [H, W, 3], 归一化后
        """
        image = image.astype(np.float32)
        image = (image - self.MEAN * self.MAX_PIXEL_VALUE) / (
            self.STD * self.MAX_PIXEL_VALUE
        )
        return image

    def _build_corner_targets(self, vertices):
        corner_binary = np.zeros((self.window_size, self.window_size), dtype=np.float32)
        corner_gaussian = np.zeros_like(corner_binary)
        for y, x in vertices:
            if 0 <= y < self.window_size and 0 <= x < self.window_size:
                corner_binary[y, x] = 1.0
                draw_gaussian(corner_gaussian, (y, x), self.gaussian_sigma)
        return corner_binary, corner_gaussian

    def _polygon_bbox(self, polygon):
        polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if polygon.shape[0] == 0:
            return np.zeros(4, dtype=np.float32)
        ymin = float(np.min(polygon[:, 0]))
        xmin = float(np.min(polygon[:, 1]))
        ymax = float(np.max(polygon[:, 0]))
        xmax = float(np.max(polygon[:, 1]))
        return np.array([ymin, xmin, ymax, xmax], dtype=np.float32)

    def _centroid(self, polygon):
        polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if polygon.shape[0] == 0:
            return np.zeros(2, dtype=np.float32)
        return polygon.mean(axis=0).astype(np.float32)

    def _build_instance_metadata(self, roof_polygons, foot_polygons):
        instances = []
        for roof_polygon, foot_polygon in zip(roof_polygons, foot_polygons):
            roof_polygon = np.asarray(roof_polygon, dtype=np.int32).reshape(-1, 2)
            foot_polygon = np.asarray(foot_polygon, dtype=np.int32).reshape(-1, 2)
            roof_bbox = self._polygon_bbox(roof_polygon)
            foot_bbox = self._polygon_bbox(foot_polygon)
            building_bbox = np.array(
                [
                    min(roof_bbox[0], foot_bbox[0]),
                    min(roof_bbox[1], foot_bbox[1]),
                    max(roof_bbox[2], foot_bbox[2]),
                    max(roof_bbox[3], foot_bbox[3]),
                ],
                dtype=np.float32,
            )
            roof_centroid = self._centroid(roof_polygon)
            foot_centroid = self._centroid(foot_polygon)
            offset_yx = roof_centroid - foot_centroid
            instances.append(
                {
                    "roof_polygon": roof_polygon,
                    "foot_polygon": foot_polygon,
                    "roof_bbox": roof_bbox,
                    "foot_bbox": foot_bbox,
                    "building_bbox": building_bbox,
                    "roof_centroid": roof_centroid,
                    "foot_centroid": foot_centroid,
                    "offset_yx": offset_yx.astype(np.float32),
                }
            )
        return instances

    def __getitem__(self, indx):
        idx = self.img_ids[indx]
        img = self.img_annotations.loadImgs(idx)[0]

        img_path = os.path.join(self.cache_path, "512images", img["file_name"])
        image = io.imread(img_path)

        ann_ids = self.img_annotations.getAnnIds(imgIds=idx)
        coco_annotations = self.img_annotations.loadAnns(ann_ids)
        random.shuffle(coco_annotations)

        roof_corner_mask = np.zeros((self.window_size, self.window_size))
        foot_corner_mask = np.zeros((self.window_size, self.window_size))
        mask = np.zeros((self.window_size, self.window_size))
        foot_mask = np.zeros((self.window_size, self.window_size))

        roof_gt_index = {}
        foot_gt_index = {}
        roof_gt_indices = []
        foot_gt_indices = []
        building_roof_polygons = []
        building_foot_polygons = []

        r_k = 0
        f_k = 0
        num_objs = len(coco_annotations)

        for i in range(num_objs):
            skip = False
            roof_corner_points = np.flip(
                np.array(coco_annotations[i]["segmentation"][0]).reshape(-1, 2), 1
            ).astype(int)
            foot_corner_points = np.flip(
                np.array(coco_annotations[i]["footprint_mask"]).reshape(-1, 2), 1
            ).astype(int)

            roof_corner_points = np.clip(roof_corner_points, 0, self.window_size - 1)
            foot_corner_points = np.clip(foot_corner_points, 0, self.window_size - 1)
            roof_indices = clean_roof(roof_corner_points)
            foot_indices = clean_foot(foot_corner_points)

            if len(roof_indices) - 1 != len(foot_indices):
                continue
            if roof_indices.shape[0] - 1 < 3:
                continue
            if roof_indices.shape[0] + len(roof_gt_index) > self.corner_points:
                continue

            for x, y in roof_indices[:-1]:
                if (x, y) in roof_gt_index:
                    skip = True
                    break
            for x, y in foot_indices:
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

            roof_corner_mask[roof_indices[:-1][:, 0], roof_indices[:-1][:, 1]] = 1
            foot_corner_mask[foot_indices[:, 0], foot_indices[:, 1]] = 1
            roof_gt_indices.append(roof_indices.tolist())
            foot_gt_indices.append(foot_indices.tolist())
            building_roof_polygons.append(np.asarray(roof_indices[:-1], dtype=np.int32))
            building_foot_polygons.append(np.asarray(foot_indices, dtype=np.int32))

            rle = cocomask.frPyObjects(
                coco_annotations[i]["segmentation"], self.window_size, self.window_size
            )
            m = cocomask.decode(rle).astype("float32").reshape(
                (self.window_size, self.window_size)
            )
            mask = mask + m

            foot_rle = cocomask.frPyObjects(
                [coco_annotations[i]["footprint_mask"]], self.window_size, self.window_size
            )
            fm = cocomask.decode(foot_rle).astype("float32").reshape(
                (self.window_size, self.window_size)
            )
            foot_mask = foot_mask + fm

        roof_vertices = np.asarray(
            [v for polygon in roof_gt_indices for v in polygon[:-1]], dtype=np.int32
        ).reshape(-1, 2)
        foot_vertices = np.asarray(
            [v for polygon in foot_gt_indices for v in polygon], dtype=np.int32
        ).reshape(-1, 2)

        roof_gt_permutation_matrix = np.zeros((self.corner_points, self.corner_points))
        num_vertices = 0
        for polygon in roof_gt_indices:
            n = len(polygon)
            num_vertices += n - 1
            for i in range(n - 1):
                v1 = polygon[i]
                v2 = polygon[(i + 1) % (n - 1)]
                roof_gt_permutation_matrix[roof_gt_index[tuple(v1)]][
                    roof_gt_index[tuple(v2)]
                ] = 1
        roof_gt_permutation_matrix[
            range(num_vertices, self.corner_points),
            range(num_vertices, self.corner_points),
        ] = 1

        rf_gt_permutation_matrix = np.zeros((2 * self.corner_points, 2 * self.corner_points))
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
                num_vertices : self.corner_points, num_vertices : self.corner_points
            ],
            1,
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix[
                self.corner_points + num_vertices :, self.corner_points + num_vertices :
            ],
            1,
        )

        rf_gt_permutation_matrix_dust = np.zeros((self.corner_points + 1, self.corner_points + 1))
        np.fill_diagonal(rf_gt_permutation_matrix_dust[:num_vertices, :num_vertices], 1)
        rf_gt_permutation_matrix_dust[num_vertices : self.corner_points, self.corner_points] = 1
        rf_gt_permutation_matrix_dust[self.corner_points, num_vertices : self.corner_points] = 1
        rf_gt_permutation_matrix_dust[self.corner_points, self.corner_points] = num_vertices

        if self.shuffle:
            result = shuffle_all_graph_data_full(
                roof_gt_index,
                foot_gt_index,
                roof_gt_permutation_matrix,
                rf_gt_permutation_matrix,
                rf_gt_permutation_matrix_dust,
                self.corner_points,
            )
            roof_gt_index = result["roof_gt_index"]
            foot_gt_index = result["foot_gt_index"]
            roof_gt_permutation_matrix = result["roof_perm_matrix"]
            rf_gt_permutation_matrix = result["rf_perm_matrix"]
            rf_gt_permutation_matrix_dust = result["rf_perm_matrix_dust"]

        masks = [mask, foot_mask, roof_corner_mask, foot_corner_mask]

        if self.transform:
            all_vertices = np.vstack((roof_vertices, foot_vertices)).reshape(-1, 2)
            augmentations = self.data_transform(
                image=image, masks=masks, keypoints=all_vertices.tolist()
            )
            image = augmentations["image"]
            mask = augmentations["masks"][0]
            foot_mask = augmentations["masks"][1]
            roof_corner_mask = augmentations["masks"][2]
            foot_corner_mask = augmentations["masks"][3]

            expected_num_vertices = len(roof_vertices) + len(foot_vertices)
            transformed = np.asarray(
                [
                    [
                        int(np.clip(v[0], 0, self.window_size - 1)),
                        int(np.clip(v[1], 0, self.window_size - 1)),
                    ]
                    for v in augmentations["keypoints"]
                ],
                dtype=np.int32,
            ).reshape(-1, 2)
            if len(transformed) != expected_num_vertices:
                raise RuntimeError(
                    f"Augmented keypoint count mismatch for image_id={idx}: "
                    f"expected={expected_num_vertices}, got={len(transformed)}"
                )
            roof_vertices1 = transformed[: len(roof_vertices)]
            foot_vertices1 = transformed[len(roof_vertices) :]

            transform_roof_index = {}
            transform_foot_index = {}
            for (x, y), (u, v) in zip(roof_vertices, roof_vertices1):
                transform_roof_index[(u, v)] = roof_gt_index[(x, y)]
            for (x, y), (u, v) in zip(foot_vertices, foot_vertices1):
                transform_foot_index[(u, v)] = foot_gt_index[(x, y)]
            roof_gt_index = transform_roof_index
            foot_gt_index = transform_foot_index
            roof_vertices = roof_vertices1
            foot_vertices = foot_vertices1
            # image = self.preprocess_sam(image)
        # else:
        #     image = self.preprocess_sam(image)
        image = image.astype(np.float32) / 255.0

        roof_polygons_after = []
        foot_polygons_after = []
        roof_cursor = 0
        for polygon in building_roof_polygons:
            count = len(polygon)
            roof_polygons_after.append(roof_vertices[roof_cursor : roof_cursor + count].copy())
            roof_cursor += count
        foot_cursor = 0
        for polygon in building_foot_polygons:
            count = len(polygon)
            foot_polygons_after.append(foot_vertices[foot_cursor : foot_cursor + count].copy())
            foot_cursor += count

        building_meta = {
            "image_id": int(idx),
            "file_name": img["file_name"],
            "instances": self._build_instance_metadata(
                roof_polygons_after, foot_polygons_after
            ),
        }

        mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
        foot_mask = np.clip(foot_mask, 0.0, 1.0).astype(np.float32)
        roof_corner_binary, roof_corner_gaussian = self._build_corner_targets(roof_vertices)
        foot_corner_binary, foot_corner_gaussian = self._build_corner_targets(foot_vertices)

        image = torch.from_numpy(image).to(torch.float32).permute(2, 0, 1)
        roof_corner_mask = torch.from_numpy(roof_corner_mask)
        foot_corner_mask = torch.from_numpy(foot_corner_mask)

        roof_corner_mask = self.dilation(roof_corner_mask)
        foot_corner_mask = self.dilation(foot_corner_mask)

        three_weight_mask_roof = torch.ones_like(roof_corner_mask).to(torch.int64)
        mask_int = torch.from_numpy(mask).to(torch.int64)
        three_weight_mask_roof[mask_int == 1] = 20
        three_weight_mask_roof[roof_corner_mask.bool()] = 200

        three_weight_mask_foot = torch.ones_like(foot_corner_mask).to(torch.int64)
        three_weight_mask_foot[mask_int == 1] = 20
        three_weight_mask_foot[foot_corner_mask.bool()] = 200

        mask = mask_int.to(torch.float32)
        foot_mask = torch.from_numpy(foot_mask).to(torch.float32)
        roof_corner_binary = torch.from_numpy(roof_corner_binary).to(torch.float32)
        foot_corner_binary = torch.from_numpy(foot_corner_binary).to(torch.float32)
        roof_corner_gaussian = torch.from_numpy(roof_corner_gaussian).to(torch.float32)
        foot_corner_gaussian = torch.from_numpy(foot_corner_gaussian).to(torch.float32)

        return (
            image,
            roof_vertices,
            roof_gt_index,
            torch.from_numpy(roof_gt_permutation_matrix).to(torch.float32),
            foot_vertices,
            foot_gt_index,
            torch.from_numpy(rf_gt_permutation_matrix).to(torch.float32),
            mask,
            roof_corner_mask,
            foot_corner_mask,
            torch.tensor(idx, dtype=torch.int64),
            three_weight_mask_roof,
            three_weight_mask_foot,
            torch.from_numpy(rf_gt_permutation_matrix_dust).to(torch.float32),
            foot_mask,
            roof_corner_binary,
            foot_corner_binary,
            roof_corner_gaussian,
            foot_corner_gaussian,
            building_meta,
        )


def build_graph_geometry_dataset(**kwargs):
    return GraphGeometryDatasetBase(**kwargs)
