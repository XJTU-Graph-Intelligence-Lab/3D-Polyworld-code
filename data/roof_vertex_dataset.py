import os
import random

import albumentations as A
import cv2
import numpy as np
import torch
from pycocotools import mask as cocomask
from pycocotools.coco import COCO
from skimage import io
from torch.utils.data import Dataset


def clean_roof(indices):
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


def is_clockwise(xy):
    x, y = xy[:, 0], xy[:, 1]
    return (x * np.roll(y, -1)).sum() - (y * np.roll(x, -1)).sum() < 0


def build_train_transform():
    return A.Compose(
        [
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
        ],
        keypoint_params=A.KeypointParams(format="yx", remove_invisible=False),
    )


def build_val_transform():
    return None


def draw_gaussian(heatmap, center, sigma):
    y, x = int(center[0]), int(center[1])
    height, width = heatmap.shape
    radius = max(1, int(3 * sigma))

    y0 = max(0, y - radius)
    y1 = min(height, y + radius + 1)
    x0 = max(0, x - radius)
    x1 = min(width, x + radius + 1)
    if y0 >= y1 or x0 >= x1:
        return heatmap

    yy, xx = np.mgrid[y0:y1, x0:x1]
    gaussian = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma * sigma))
    heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], gaussian)
    return heatmap


class BuildingCornerDetDatasetV2(Dataset):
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
            roof_corner_points = np.flip(
                np.array(ann["segmentation"][0]).reshape(-1, 2), 1
            ).astype(np.int32)
            if not is_clockwise(roof_corner_points):
                roof_corner_points = roof_corner_points[::-1]
        elif self.dataset_type == "relabel":
            roof_corner_points = np.flip(np.array(ann["roof"]), 1).astype(np.int32)
        elif self.dataset_type == "refine":
            roof_corner_points = np.flip(
                np.array(ann["segmentation1"]).reshape(-1, 2), 1
            ).astype(np.int32)
        else:
            raise ValueError(f"Invalid dataset type: {self.dataset_type}")

        roof_corner_points = np.clip(roof_corner_points, 0, self.window_size - 1)
        return clean_roof(roof_corner_points)

    def _load_building_mask(self, ann):
        if self.dataset_type == "raw":
            rle = cocomask.frPyObjects(
                ann["segmentation"], self.window_size, self.window_size
            )
        elif self.dataset_type == "relabel":
            rle = cocomask.frPyObjects(
                [sum(ann["roof"], [])], self.window_size, self.window_size
            )
        elif self.dataset_type == "refine":
            rle = cocomask.frPyObjects(
                [ann["segmentation1"]], self.window_size, self.window_size
            )
        else:
            raise ValueError(f"Invalid dataset type: {self.dataset_type}")

        mask = cocomask.decode(rle).astype(np.float32)
        return mask.reshape((self.window_size, self.window_size))

    def _build_targets(self, roof_vertices, building_mask):
        corner_binary = np.zeros(
            (self.window_size, self.window_size), dtype=np.float32
        )
        corner_gaussian = np.zeros_like(corner_binary)

        for y, x in roof_vertices:
            if not (0 <= y < self.window_size and 0 <= x < self.window_size):
                continue
            corner_binary[y, x] = 1.0
            draw_gaussian(corner_gaussian, (y, x), self.gaussian_sigma)

        building_mask = np.clip(building_mask, 0.0, 1.0).astype(np.float32)
        return building_mask, corner_binary, corner_gaussian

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

        building_mask = np.zeros((self.window_size, self.window_size), dtype=np.float32)
        roof_vertices = []
        used_vertices = set()

        for ann in annotations:
            roof_indices = self._load_vertices(ann)
            if roof_indices.shape[0] - 1 < 3:
                continue

            unique_vertices = []
            skip = False
            for y, x in roof_indices[:-1]:
                if (y, x) in used_vertices:
                    skip = True
                    break
                unique_vertices.append([y, x])
            if skip:
                continue

            building_mask += self._load_building_mask(ann)
            for y, x in unique_vertices:
                used_vertices.add((y, x))
            roof_vertices.extend(unique_vertices)

        if len(roof_vertices) == 0:
            roof_vertices_np = np.zeros((0, 2), dtype=np.int32)
        else:
            roof_vertices_np = np.array(roof_vertices, dtype=np.int32)

        if self.transform:
            augmentations = self.transform(
                image=image,
                masks=[np.clip(building_mask, 0.0, 1.0)],
                keypoints=roof_vertices_np if len(roof_vertices_np) > 0 else [],
            )
            image = augmentations["image"]
            building_mask = augmentations["masks"][0]
            roof_vertices_np = np.array(augmentations["keypoints"], dtype=np.int32)
            if roof_vertices_np.size > 0:
                roof_vertices_np = np.clip(roof_vertices_np, 0, self.window_size - 1)

        building_mask, corner_binary, corner_gaussian = self._build_targets(
            roof_vertices_np, building_mask
        )

        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1).to(torch.float32)

        return {
            "image": image,
            "building_mask": torch.from_numpy(building_mask).to(torch.float32),
            "corner_binary": torch.from_numpy(corner_binary).to(torch.float32),
            "corner_gaussian": torch.from_numpy(corner_gaussian).to(torch.float32),
            "roof_vertices": roof_vertices_np.astype(np.int32),
            "image_id": torch.tensor(idx, dtype=torch.int64),
        }


def build_det_dataset_v2(
    annotation_name,
    cache_path="./datasets/bonai",
    dataset_type="raw",
    transform=None,
    exclude=None,
    gaussian_sigma=3.0,
):
    return BuildingCornerDetDatasetV2(
        annotation_name=annotation_name,
        cache_path=cache_path,
        dataset_type=dataset_type,
        transform=transform,
        exclude=exclude,
        gaussian_sigma=gaussian_sigma,
    )
