import os
import random

import numpy as np
import torch
from pycocotools import mask as cocomask
from pycocotools.coco import COCO
from skimage import io
from torch.utils.data import Dataset

from data.roof_vertex_dataset import (
    build_train_transform,
    build_val_transform,
    draw_gaussian,
    is_clockwise,
)


def clean_foot(indices):
    cleaned_indices = {}
    k = 0
    for x, y in indices:
        if (x, y) not in cleaned_indices:
            cleaned_indices[(x, y)] = k
            k += 1

    for coord, idx in cleaned_indices.items():
        indices[idx] = list(coord)

    indices = indices[: len(cleaned_indices)]
    indices = np.append(indices, indices[0]).reshape(-1, 2)
    return np.array(indices, dtype=np.int32)


class BuildingFootCornerDetDatasetV2(Dataset):
    def __init__(
        self,
        annotation_name,
        img_size=512,
        cache_path="./datasets/bonai",
        image_subdir="512images",
        transform=None,
        exclude=None,
        dataset_type="raw",
        gaussian_sigma=3.0,
        shuffle_instances=False,
    ):
        self.dataset_type = dataset_type
        self.transform = transform
        self.cache_path = cache_path
        self.image_subdir = image_subdir
        self.window_size = img_size
        self.gaussian_sigma = gaussian_sigma
        self.shuffle_instances = shuffle_instances

        self.img_annotations = COCO(annotation_name)
        self.cat_id = self.img_annotations.getCatIds()
        self.img_ids = self.img_annotations.getImgIds(catIds=self.cat_id)

        if exclude is not None:
            with open(exclude, "r") as f:
                bad_images = [int(line.strip()) for line in f.readlines()]
            self.img_ids = [img_id for img_id in self.img_ids if img_id not in bad_images]

    def __len__(self):
        return len(self.img_ids)

    def _load_vertices(self, ann):
        if self.dataset_type == "raw":
            foot_corner_points = np.flip(
                np.array(ann["footprint_mask"]).reshape(-1, 2), 1
            ).astype(np.int32)
            if not is_clockwise(foot_corner_points):
                foot_corner_points = foot_corner_points[::-1]
        elif self.dataset_type == "relabel":
            foot_corner_points = np.flip(np.array(ann["foot"]), 1).astype(np.int32)
        elif self.dataset_type == "refine":
            foot_corner_points = np.flip(
                np.array(ann["footprint1"]).reshape(-1, 2), 1
            ).astype(np.int32)
        else:
            raise ValueError(f"Invalid dataset type: {self.dataset_type}")

        foot_corner_points = np.clip(foot_corner_points, 0, self.window_size - 1)
        return clean_foot(foot_corner_points)

    def _load_footprint_mask(self, ann):
        if self.dataset_type == "raw":
            rle = cocomask.frPyObjects(
                [ann["footprint_mask"]], self.window_size, self.window_size
            )
        elif self.dataset_type == "relabel":
            rle = cocomask.frPyObjects(
                [sum(ann["foot"], [])], self.window_size, self.window_size
            )
        elif self.dataset_type == "refine":
            rle = cocomask.frPyObjects(
                [ann["footprint1"]], self.window_size, self.window_size
            )
        else:
            raise ValueError(f"Invalid dataset type: {self.dataset_type}")

        mask = cocomask.decode(rle).astype(np.float32)
        return mask.reshape((self.window_size, self.window_size))

    def _build_targets(self, foot_vertices, footprint_mask):
        corner_binary = np.zeros(
            (self.window_size, self.window_size), dtype=np.float32
        )
        corner_gaussian = np.zeros_like(corner_binary)

        for y, x in foot_vertices:
            if not (0 <= y < self.window_size and 0 <= x < self.window_size):
                continue
            corner_binary[y, x] = 1.0
            draw_gaussian(corner_gaussian, (y, x), self.gaussian_sigma)

        footprint_mask = np.clip(footprint_mask, 0.0, 1.0).astype(np.float32)
        return footprint_mask, corner_binary, corner_gaussian

    def __getitem__(self, indx):
        idx = self.img_ids[indx]
        img_meta = self.img_annotations.loadImgs(idx)[0]
        img_path = os.path.join(
            self.cache_path, self.image_subdir, img_meta["file_name"]
        )

        image = io.imread(img_path)
        ann_ids = self.img_annotations.getAnnIds(imgIds=idx)
        annotations = self.img_annotations.loadAnns(ann_ids)

        if self.shuffle_instances:
            random.shuffle(annotations)

        footprint_mask = np.zeros((self.window_size, self.window_size), dtype=np.float32)
        foot_vertices = []
        used_vertices = set()

        for ann in annotations:
            foot_indices = self._load_vertices(ann)
            if foot_indices.shape[0] - 1 < 3:
                continue

            unique_vertices = []
            skip = False
            for y, x in foot_indices[:-1]:
                if (y, x) in used_vertices:
                    skip = True
                    break
                unique_vertices.append([y, x])
            if skip:
                continue

            footprint_mask += self._load_footprint_mask(ann)
            for y, x in unique_vertices:
                used_vertices.add((y, x))
            foot_vertices.extend(unique_vertices)

        if len(foot_vertices) == 0:
            foot_vertices_np = np.zeros((0, 2), dtype=np.int32)
        else:
            foot_vertices_np = np.array(foot_vertices, dtype=np.int32)

        if self.transform:
            augmentations = self.transform(
                image=image,
                masks=[np.clip(footprint_mask, 0.0, 1.0)],
                keypoints=foot_vertices_np if len(foot_vertices_np) > 0 else [],
            )
            image = augmentations["image"]
            footprint_mask = augmentations["masks"][0]
            foot_vertices_np = np.array(augmentations["keypoints"], dtype=np.int32)
            if foot_vertices_np.size > 0:
                foot_vertices_np = np.clip(foot_vertices_np, 0, self.window_size - 1)

        footprint_mask, corner_binary, corner_gaussian = self._build_targets(
            foot_vertices_np, footprint_mask
        )

        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1).to(torch.float32)

        return {
            "image": image,
            "footprint_mask": torch.from_numpy(footprint_mask).to(torch.float32),
            "corner_binary": torch.from_numpy(corner_binary).to(torch.float32),
            "corner_gaussian": torch.from_numpy(corner_gaussian).to(torch.float32),
            "foot_vertices": foot_vertices_np.astype(np.int32),
            "image_id": torch.tensor(idx, dtype=torch.int64),
        }


def build_det_bottom_dataset_v2(
    annotation_name,
    cache_path="./datasets/bonai",
    dataset_type="raw",
    transform=None,
    exclude=None,
    gaussian_sigma=3.0,
):
    return BuildingFootCornerDetDatasetV2(
        annotation_name=annotation_name,
        cache_path=cache_path,
        dataset_type=dataset_type,
        transform=transform,
        exclude=exclude,
        gaussian_sigma=gaussian_sigma,
    )

