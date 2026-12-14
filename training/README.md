# Training Entry Points

This directory contains the core training entry points used by the 3D-PolyWorld
pipeline. The scripts are optional for the demo release; they document and
reproduce the main training stages when the full BONAI-style training data and
pretrained checkpoints are available.

## Stages

| Stage | Entry | Config | Output checkpoint |
| --- | --- | --- | --- |
| Roof vertex detector | `training/train_roof_vertex_detector.py` | `training/configs/train_roof_vertex_detector_bonai.yaml` | `roof_detector.pth` |
| Footprint vertex detector | `training/train_footprint_vertex_detector.py` | `training/configs/train_footprint_vertex_detector_bonai.yaml` | `footprint_detector.pth` |
| Roof-anchored topology reasoner | `training/train_roof_anchored_topology.py` | `training/configs/train_roof_anchored_topology_bonai.yaml` | `roof_anchored_topology.pth` |
| 3D-PolyWorld graph model | `training/train_3d_polyworld.py` | `training/configs/train_3d_polyworld_bonai.yaml` | `3d_polyworld.pth` |

## Usage

Run from the release root:

```bash
NUM_GPUS=1 bash training/scripts/train_roof_vertex_detector.sh
NUM_GPUS=1 bash training/scripts/train_footprint_vertex_detector.sh
NUM_GPUS=1 bash training/scripts/train_roof_anchored_topology.sh
NUM_GPUS=1 bash training/scripts/train_3d_polyworld.sh
```

The default configs use relative dataset/checkpoint placeholders under
`./datasets/bonai` and `./checkpoints`. Update those paths for the local
training environment before launching full training.

## 顶部多边形：B2 圆谐 M=2

配置：`training/configs/train_roof_anchored_topology_bonai_b2.yaml`。
启动：`training/scripts/train_roof_anchored_topology_b2.sh`。
复用 `train_roof_anchored_topology.py`，训练屋顶顶点检测、拓扑连接及候选边辅助监督。

```bash
# 只解析配置并显示启动命令，不检查数据、不启动训练。
bash training/scripts/train_roof_anchored_topology_b2.sh --dry-run

# 单卡训练，默认每卡 batch_size=4。
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 JOB_ID=b2_m2 \
  bash training/scripts/train_roof_anchored_topology_b2.sh

# Slurm 提交：从项目根目录提交，按集群要求指定分区。
sbatch training/scripts/train_roof_anchored_topology_b2.sh

# 使用本实验保存的 B2 checkpoint 继续训练。
CHECKPOINT=./checkpoints/checkpoint_epoch_15.pth \
  bash training/scripts/train_roof_anchored_topology_b2.sh
```

启动前设置配置中的 `data.train_data`、`data.val_data`、`data.cache_path` 及两个视觉骨干的 `pretrained_model_path`。加载器从 `cache_path/512images/<COCO file_name>` 读取图像；不支持仅修改标注路径来隐式切换图像根目录。启动脚本会先检查输入路径；也可通过 `CONFIG_FILE` 指定另一份 B2 M=2 配置。

新配置通过 `model.gnn.implementation: circular_harmonics_b2` 选择 B2，原配置仍使用原模型。`mmax=2`、4 层、64 通道，默认 200 epochs、Adam `lr=0.001`，其余主要超参数沿用已有顶部多边形配置。`edge_score` 放在 `model.gnn` 内以匹配模型实际读取位置。配置默认不加载完整拓扑 checkpoint，只初始化视觉骨干；旧的一阶 GNN 权重不能作为 B2 的恢复权重。

权重保存到 `outputs/checkpoints/<时间>_roof_anchored_topology_bonai_b2_m2_<JOB_ID>/`，TensorBoard 日志位于 `outputs/logs/` 下相同实验名的目录。Slurm 模式下 `JOB_ID` 默认取作业号，标准输出与错误写入 release 根目录的 `roof-topology-b2-m2-%j.out/.err`。脚本默认使用 Slurm 提交目录或本地脚本所在的项目根目录，可用 `PROJECT_ROOT` 覆盖；脚本本身不自动提交作业。

## 顶部训练接口与验证

`forward_roof_batch` 将 collate 后的数据拆分为 `image`、`gt_vertices`、`gt_index`、`sorted_thr`、`nms_num`，调用模型显式接口。训练和验证统一读取返回字典中的 `det_logits`、`sinkhorn_log_prob`、`valid_mask`、`pair_mask`、`graph` 及 `edge_aux`，不再按旧接口传入整个 batch 并解包六元组。

`edge_aux` 包含候选边 `edge_logits` 和展平节点索引 `edge_index`，与稠密拓扑评分复用同一次边预测结果。检测器前向保留梯度，仅 NMS 候选点选择 detach，因此总损失可以联合训练检测器和拓扑分支。

验证时切换到 eval 模式并在结束后恢复原模式；总损失与训练一致，包含加权边辅助项。多边形预测只使用检测候选点，不使用 GT 对齐，通过 `permutations_to_polygons(..., out="coco")` 导出 `(x,y)` 坐标。DDP 验证汇总各 rank 的损失及预测，由 rank 0 写入结果，合并时按图像 ID 去重。

接口回归测试命令：

```bash
python -m pytest training/test_roof_topology_interface.py models/GNN/circular_harmonics_b2/test_b2.py -q
```

接口测试使用小型图像编码器，保留真实 B2、NMS、评分头和损失，检查检测梯度、单次边 logits 计算、验证导出以及连续两步 Gloo DDP 训练；这些测试不替代完整 SAM 骨干的 GPU 训练验证。

## B2 续训

将权重放入 `checkpoints/best_val_loss.pth`，或用 `CHECKPOINT` 指定文件。纯权重文件将重新初始化优化器与调度器，可用 `START_EPOCH` 指定从零开始计数的起始轮次。含有 epoch 字段的结构化断点默认从下一轮开始。

```bash
bash training/scripts/resume_roof_anchored_topology_b2.sh --dry-run
sbatch training/scripts/resume_roof_anchored_topology_b2.sh
```
