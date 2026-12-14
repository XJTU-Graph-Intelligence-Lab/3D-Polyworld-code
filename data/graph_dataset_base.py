import os
from skimage import io
from pycocotools.coco import COCO
import torch
import numpy as np
from torch.utils.data import Dataset
import random
from pycocotools import mask as cocomask
import torch.nn.functional as F
import albumentations as A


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

def collate_fn(batch):
    return tuple(zip(*batch))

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
    """
    xy: (N,2) ndarray，不要求首尾重复
    True  -> 顺时针
    False -> 逆时针
    """
    x, y = xy[:, 0], xy[:, 1]
    return (x * np.roll(y, -1)).sum() - (y * np.roll(x, -1)).sum() < 0

def shuffle_all_graph_data_full(
    roof_gt_index,           # 只包含有效顶点的index
    foot_gt_index,
    roof_perm_matrix,        # (N, N)
    rf_perm_matrix,          # (2N, 2N)
    rf_perm_matrix_dust,     # (N+1, N+1) 或 (2N+1, 2N+1)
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
        new_idx = inv_perm_roof[old_idx]
        roof_gt_index_shuffled[(x, y)] = new_idx
    
    foot_gt_index_shuffled = {}
    for (x, y), old_idx in foot_gt_index.items():
        new_idx = inv_perm_foot[old_idx]
        foot_gt_index_shuffled[(x, y)] = new_idx
    
    # ========== 4. Shuffle Permutation矩阵（全部N×N）==========
    roof_perm_shuffled = roof_perm_matrix[perm_roof][:, perm_roof]
    
    # ========== 5. Shuffle RF矩阵（2N×2N）==========
    perm_2n = np.concatenate([perm_roof, perm_foot + N])
    rf_perm_shuffled = rf_perm_matrix[perm_2n][:, perm_2n]
    
    # ========== 6. Shuffle Dustbin矩阵 ==========
    # 行perm: roof顶点 (0:N) + dustbin行 (N)
    perm_rows = np.zeros(N + 1, dtype=int)
    perm_rows[:N] = perm_roof
    perm_rows[N] = N  # dustbin行位置不变
    # 列perm: foot顶点 (0:N) + dustbin列 (N)  
    perm_cols = np.zeros(N + 1, dtype=int)
    perm_cols[:N] = perm_foot
    perm_cols[N] = N
    
    rf_perm_dust_shuffled = rf_perm_matrix_dust[perm_rows][:, perm_cols]
    
    return {
        'roof_gt_index': roof_gt_index_shuffled,
        'foot_gt_index': foot_gt_index_shuffled,
        'roof_perm_matrix': roof_perm_shuffled,
        'rf_perm_matrix': rf_perm_shuffled,
        'rf_perm_matrix_dust': rf_perm_dust_shuffled,
        'perm_roof': perm_roof,      # 全部N个元素的perm
        'perm_foot': perm_foot,
        'inv_perm_roof': inv_perm_roof,
        'inv_perm_foot': inv_perm_foot,
    }

class build_dataset_aug(Dataset):
    # SAM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    # SAM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    MEAN = np.array([0,0,0], dtype=np.float32)
    STD = np.array([1,1,1], dtype=np.float32)
    MAX_PIXEL_VALUE = 255.0
    # STD = np.array([255,255,255], dtype=np.float32)

    def __init__(
        self,
        annotation_name,
        img_size,
        cache_path,
        max_corner_points,
        dilation_kernel,
        gaussian_sigma=3.0,
        transform=False,
        exclude = None,
        shuffle = False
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
            with open(exclude,'r') as f:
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
               A.RandomRotate90(p=1.),
            # A.RandomBrightnessContrast(p=0.5),
            # A.ColorJitter(),
            # A.ToGray(p=0.4),
            # A.GaussNoise(),
                A.Normalize(
                mean=self.MEAN.tolist(),
                std=self.STD.tolist(),
                max_pixel_value=self.MAX_PIXEL_VALUE
            ),
            ],
            keypoint_params=A.KeypointParams(format='yx', remove_invisible=False)
        )

        ##增加数据增强的样式
        # transform = A.Compose(
        #     [
        #         A.RandomRotate90(p=0.5),  # 随机 90 度旋转
        #         A.Flip(p=0.5),            # 随机水平/垂直翻转
        #         A.ShiftScaleRotate(       # 随机平移、缩放、旋转
        #             shift_limit=0.0625,   # 平移范围
        #             scale_limit=0.1,      # 缩放范围
        #             rotate_limit=45,      # 旋转角度范围
        #             p=0.5
        #         ),
        #         A.RandomBrightnessContrast( # 光照增强
        #             brightness_limit=0.2,
        #             contrast_limit=0.2,
        #             p=0.5
        #         ),
        #         A.GaussNoise(p=0.3),       # 加入高斯噪声
        #         A.Normalize(
        #             mean=[0.485, 0.456, 0.406],  # 建议改为 ImageNet 统计值
        #             std=[0.229, 0.224, 0.225],
        #             max_pixel_value=255.0
        #         ),
        #     ],
        #     keypoint_params=A.KeypointParams(format='yx', remove_invisible=False)
        # )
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
        foot_mask = np.zeros((self.window_size, self.window_size))

        roof_gt_index = {}
        foot_gt_index = {}
        r_k = 0
        f_k = 0
        roof_gt_indices = []
        foot_gt_indices = []
        for i in range(num_objs):  ### num_objs个多边形
            skip = False
            roof_corner_points = np.flip(
                    np.array(coco_annotations[i]["segmentation"][0]).reshape(-1,2), 1
                ).astype(int)

            foot_corner_points = np.flip(
                    np.array(coco_annotations[i]["footprint_mask"]).reshape(-1,2), 1
                ).astype(int)

            # if not is_clockwise(roof_corner_points):     
            #     roof_corner_points = roof_corner_points[::-1]  
            # if not is_clockwise(foot_corner_points):     
            #     foot_corner_points = foot_corner_points[::-1]              

            roof_corner_points = np.clip(roof_corner_points, 0, self.window_size - 1)
            foot_corner_points = np.clip(foot_corner_points, 0, self.window_size - 1)
            roof_indices = clean_roof(roof_corner_points)
            foot_indices = clean_foot(foot_corner_points)


            if len(roof_indices)-1 != len(foot_indices) :
                # print('idx:',idx)
                # print('不同顶点个数,跳过该多边形')
                continue


            if roof_indices.shape[0] - 1 < 3:  ### 有效的多边形顶点个数必须大于等于3
                # print('个数小于3,跳过该多边形')
                continue
            if roof_indices.shape[0] + len(roof_gt_index) > self.corner_points:
                # print('超过最大顶点数,跳过该多边形')
                continue

            for x, y in roof_indices[:-1]:  # 排除具有相同点的多边形
                if (x, y) in roof_gt_index:
                    skip = True
                    # print('重复顶点,跳过该多边形')
                    break
            for x, y in foot_indices:  # 排除具有相同点的多边形
                if (x, y) in foot_gt_index:
                    skip = True
                    # print('重复顶点,跳过该多边形')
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

            rle = cocomask.frPyObjects(coco_annotations[i]["segmentation"],
                    self.window_size,
                    self.window_size,
                )

            m = cocomask.decode(rle).astype("float32")
            m = m.reshape((self.window_size, self.window_size))
            mask = mask + m.reshape((self.window_size, self.window_size))

            foot_rle = cocomask.frPyObjects(
                [coco_annotations[i]["footprint_mask"]],
                self.window_size,
                self.window_size,
            )
            fm = cocomask.decode(foot_rle).astype("float32")
            fm = fm.reshape((self.window_size, self.window_size))
            foot_mask = foot_mask + fm

        roof_vertices = [v for polygon in roof_gt_indices for v in polygon[:-1]]
        foot_vertices = [v for polygon in foot_gt_indices for v in polygon]
        
        if len(roof_vertices) == 0 or len(foot_vertices) == 0:
            print('idx:',idx)
            print('roof_vertices:',len(roof_vertices))
            print('foot_vertices:',len(foot_vertices))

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

        # range_size = self.corner_points - num_vertices
        # if range_size <= 50:
        #     # 小于等于50个点，全部设为自环
        #     selected_positions = np.arange(num_vertices, self.corner_points)
        # else:
        #     # 大于50个点，随机选择50个
        #     random_indices = np.random.choice(range_size, size=10, replace=False)
        #     selected_positions = num_vertices + random_indices
        # roof_gt_permutation_matrix[selected_positions, selected_positions] = 1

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


        rf_gt_permutation_matrix_dust = np.zeros(
            (self.corner_points+1, self.corner_points+1)
        )
        np.fill_diagonal(
            rf_gt_permutation_matrix_dust[
                :num_vertices, :num_vertices
            ],
            1,
        )
        rf_gt_permutation_matrix_dust[num_vertices : self.corner_points,self.corner_points]=1
        rf_gt_permutation_matrix_dust[self.corner_points,num_vertices : self.corner_points]=1
        rf_gt_permutation_matrix_dust[self.corner_points, self.corner_points]=num_vertices
        

        shuffle = self.shuffle
        if shuffle:
            result = shuffle_all_graph_data_full(
                                                roof_gt_index,           # 只包含有效顶点的index
                                                foot_gt_index,
                                                roof_gt_permutation_matrix,        # (N, N)
                                                rf_gt_permutation_matrix,          # (2N, 2N)
                                                rf_gt_permutation_matrix_dust,     # (N+1, N+1) 或 (2N+1, 2N+1)
                                                self.corner_points
                                                )
            roof_gt_index = result['roof_gt_index']
            foot_gt_index = result['foot_gt_index']
            roof_gt_permutation_matrix = result['roof_perm_matrix']
            rf_gt_permutation_matrix = result['rf_perm_matrix']
            rf_gt_permutation_matrix_dust = result['rf_perm_matrix_dust']


        roof_vertices = np.array(roof_vertices)
        foot_vertices = np.array(foot_vertices)
    
        # for i in range(self.corner_points):
        #     row = roof_gt_permutation_matrix[i, :]
        #     col = roof_gt_permutation_matrix[:, i]
        #     if np.sum(row) == 0 or np.sum(col) == 0:
        #         roof_gt_permutation_matrix[i, i] = 1.0

        masks = [mask, foot_mask, roof_corner_mask, foot_corner_mask]

        if len(roof_vertices) == 0 or len(foot_vertices) == 0:
            print('idx:',idx)
            print('roof_vertices:',roof_vertices.shape)
            print('foot_vertices:',foot_vertices.shape)
        
        if self.transform:
            r_f_vertices =np.vstack((roof_vertices, foot_vertices))
            augmentations = self.data_transform(image=image, masks = masks,  keypoints=r_f_vertices)
            image = augmentations['image']
            mask = augmentations['masks'][0]
            foot_mask = augmentations['masks'][1]
            roof_corner_mask = augmentations['masks'][2]
            foot_corner_mask = augmentations['masks'][3]

            transform_vertices = augmentations['keypoints']
            transform_vertices = [
                [
                    int(np.clip(x[0], 0, self.window_size - 1)),
                    int(np.clip(x[1], 0, self.window_size - 1)),
                ]
                for x in transform_vertices
            ]
            r_f_vertices1 = np.array(transform_vertices)
            expected_num_vertices = len(roof_vertices) + len(foot_vertices)
            if len(r_f_vertices1) != expected_num_vertices:
                raise RuntimeError(
                    f"Augmented keypoint count mismatch for image_id={idx}: "
                    f"expected={expected_num_vertices}, got={len(r_f_vertices1)}"
                )
            roof_vertices1 = r_f_vertices1[:len(roof_vertices)]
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

            if len(roof_vertices1) != len(roof_vertices) or len(foot_vertices1) != len(foot_vertices):
                print('变换后顶点个数不一致')
            roof_vertices = roof_vertices1
            foot_vertices = foot_vertices1
            
            
        else:
            image = self.preprocess_sam(image)    

        mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
        foot_mask = np.clip(foot_mask, 0.0, 1.0).astype(np.float32)
        roof_corner_binary, roof_corner_gaussian = self._build_corner_targets(roof_vertices)
        foot_corner_binary, foot_corner_gaussian = self._build_corner_targets(foot_vertices)

        image = torch.from_numpy(image).to(torch.float32)
        image = image.permute(2, 0, 1) 
        roof_corner_mask = torch.from_numpy(roof_corner_mask)
        foot_corner_mask = torch.from_numpy(foot_corner_mask)

        roof_corner_mask = self.dilation(roof_corner_mask)
        foot_corner_mask = self.dilation(foot_corner_mask)

        three_weight_mask_roof = torch.ones_like(roof_corner_mask).to(torch.int64)# roof_corner的位置为1，mask中除去roof_corner的位置为0，其余位置为-1
        mask = torch.from_numpy(mask).to(torch.int64)
        three_weight_mask_roof[mask==1] = 20
        three_weight_mask_roof[roof_corner_mask.bool()] = 200

        three_weight_mask_foot = torch.ones_like(foot_corner_mask).to(torch.int64) # foot_corner的位置为1，mask中除去foot_corner的位置为0，其余位置为-1
        three_weight_mask_foot[mask==1] = 20
        three_weight_mask_foot[foot_corner_mask.bool()] = 200
        
        mask = mask.to(torch.float32)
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
            mask,#torch.from_numpy(mask),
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
            
        )
