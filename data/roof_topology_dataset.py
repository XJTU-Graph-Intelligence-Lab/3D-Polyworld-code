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
            os.path.join(self.cache_path, "512images"), img["file_name"]
        )

        image = io.imread(img_path)
        image = torch.from_numpy(image).to(torch.float32)
        image = image.permute(2, 0, 1)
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

            ##加扰动
            # noise = np.random.normal(0, 2, roof_corner_points.shape)
            # noise = np.random.randint(-3, 4, size=roof_corner_points.shape)
            # roof_corner_points = np.clip(roof_corner_points + noise, 0, self.window_size - 1)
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
        ] = 0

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
            # roof_vertices,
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
            img["file_name"],
        )
