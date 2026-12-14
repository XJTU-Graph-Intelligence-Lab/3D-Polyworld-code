import os
import cv2
import yaml
import time
import json
import torch
import argparse
import numpy as np
import torch.nn.functional as F
from box import Box
from models.edge_augmented_roof_topology_reasoner import EdgeAugmentedRoofTopologyReasoner
from data.roof_topology_dataset import build_dataset
from data.roof_topology_dataset_aug import build_dataset_aug
from torch.utils.data import DataLoader,DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam, SGD, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from torch.nn import BCEWithLogitsLoss
from scripts.eval import single_annotation
from utils.utils import permutations_to_polygons
from scripts.all_coco_AP import compute_AP
from scripts.all_coco_IoU_cIoU import compute_IoU_cIoU,compute_IoU_cIoU1
from scripts.all_coco_sAP_v2 import compute_sAP
import albumentations as A

def pad_gt_with_pred(gt_points_tuple, pred_points):
    B, N, _ = pred_points.shape
    padded_gt_list = []

    for b in range(B):
        gt_pts = torch.tensor(gt_points_tuple[b], dtype=torch.float32, device=pred_points.device)  # [n1, 2]
        n1 = gt_pts.shape[0]

        # 如果标签点已经足够
        if n1 >= N:
            padded_gt = gt_pts[:N]
        else:
            pad = pred_points[b, n1:N]  # [N - n1, 2]
            padded_gt = torch.cat([gt_pts, pad], dim=0)  # [N, 2]

        padded_gt_list.append(padded_gt.unsqueeze(0))  # [1, N, 2]

    return torch.cat(padded_gt_list, dim=0)  # [B, N, 2]
def compute_connection_distance_matrix(conn_mat, gt_pts, pred_pts,sinkhorn_scores, joint_mask):
    """
    conn_mat: [B, N, N]  连接矩阵（标签点之间的连接关系）
    gt_pts:   [B, N, 2]  标签点坐标
    pred_pts: [B, N, 2]  匹配的预测点坐标
    return:
        dist_mat: [B, N, N] 距离矩阵
    """
    B, N, _ = gt_pts.shape

    col_indices = conn_mat.int().argmax(dim=-1)  # [B, N]，每行的最大值索引
    gather_indices = col_indices.unsqueeze(1).expand(B, N, N)  # [B, N, N]
    # 扩展维度做 pairwise 减法：[B, N, 1, 2] - [B, 1, N, 2] → [B, N, N, 2]
    delta = pred_pts.unsqueeze(2) - gt_pts.unsqueeze(1)  # [B, N, N, 2]

    # 欧氏距离
    dist = torch.norm(delta, dim=-1)  # [B, N, N]
    dist_reordered = dist.gather(dim=2, index=gather_indices)
    # mask = paddings.unsqueeze(2) & paddings.unsqueeze(1)  
    dist_reordered = dist_reordered * joint_mask # 只保留连接矩阵为 1 的距离
    new_loss = torch.mean(torch.diagonal(torch.exp(sinkhorn_scores)@dist_reordered, dim1=1,dim2=2).sum(dim=1)) 
    # 只保留连接矩阵为 1 的距离
    # dist = dist * conn_mat  # [B, N, N]，无连接的变为0
    # dist =  conn_mat 

    return new_loss

def save_checkpoint(
    epoch,
    model,
    optimizer,
    save_path
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(checkpoint, save_path)
    # print(f"Checkpoint saved at iteration {iteration}")

def collate_fn(batch):
    return tuple(zip(*batch))


def forward_roof_batch(model, data, device, sorted_thr, nms_num):
    """Unpack collated roof data into the reasoner's explicit forward API."""
    return model(
        image=torch.stack(data[0]).to(device),
        gt_vertices=data[1],
        gt_index=data[2],
        sorted_thr=sorted_thr,
        nms_num=nms_num,
    )

def get_param_groups(model, lr, weight_decay, freeze_prefixes=None):
    """
    Build optimizer parameter groups.

    - Parameters whose name contains any prefix in `freeze_prefixes` will be frozen (requires_grad=False)
      and excluded from optimizer groups.
    - Parameters with "backbone" in their name get a reduced lr (0.1*lr).
    - All other trainable parameters use `lr`.

    Args:
        model: torch.nn.Module
        lr: base learning rate
        weight_decay: weight decay
        freeze_prefixes: list of substrings; if a parameter name contains any, it will be frozen
    """
    if freeze_prefixes is None:
        freeze_prefixes = []

    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        # Freeze explicit groups by name substring
        if any(pfx in name for pfx in freeze_prefixes):
            param.requires_grad = False
            continue
        if not param.requires_grad:
            continue
        if "backbone" in name:  # 根据参数名匹配 backbone
            backbone_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": 0.01 * lr},
        {"params": other_params, "lr": lr},
    ]
    return torch.optim.Adam(param_groups, weight_decay=weight_decay)


def compute_edge_aux_loss(edge_aux, gt_permutation, paddings, pos_weight=None, undirected=True):
    if edge_aux is None:
        return gt_permutation.new_tensor(0.0)

    edge_logits = edge_aux["edge_logits"]
    edge_index = edge_aux["edge_index"]
    B, N, _ = gt_permutation.shape

    src = edge_index[0].to(gt_permutation.device)
    dst = edge_index[1].to(gt_permutation.device)
    batch_idx = torch.div(src, N, rounding_mode="floor")
    src_local = src % N
    dst_local = dst % N

    valid = (
        (batch_idx >= 0)
        & (batch_idx < B)
        & (torch.div(dst, N, rounding_mode="floor") == batch_idx)
        & (src_local >= 0)
        & (src_local < N)
        & (dst_local >= 0)
        & (dst_local < N)
        & (src_local != dst_local)
    )
    valid = valid & paddings[batch_idx.clamp(0, B - 1), src_local.clamp(0, N - 1)]
    valid = valid & paddings[batch_idx.clamp(0, B - 1), dst_local.clamp(0, N - 1)]

    if not valid.any():
        return edge_logits.sum() * 0.0

    batch_idx = batch_idx[valid]
    src_local = src_local[valid]
    dst_local = dst_local[valid]
    edge_logits = edge_logits[valid]

    labels = gt_permutation[batch_idx, src_local, dst_local].bool()
    if undirected:
        labels = labels | gt_permutation[batch_idx, dst_local, src_local].bool()
    labels = labels.float()

    pos_weight_tensor = None
    if pos_weight is not None:
        pos_weight_tensor = edge_logits.new_tensor([float(pos_weight)])

    return F.binary_cross_entropy_with_logits(
        edge_logits,
        labels,
        pos_weight=pos_weight_tensor,
    )


@torch.no_grad()
def evaluate_nms_edge_aux(dataloader, model, lossFunc, result_path, device,
                          sorted_thr=None, nms_num=None, edge_aux_weight=0.1,
                          edge_aux_pos_weight=20.0, edge_aux_undirected=True):
    module = model.module if hasattr(model, "module") else model
    sorted_thr = module.sorted_nms_graph if sorted_thr is None else sorted_thr
    nms_num = module.nms_num if nms_num is None else nms_num
    was_training = model.training
    model.eval()
    # Sample-weighted loss sums, plus count, support both plain and DDP models.
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    predictions_by_image = {}
    try:
        for data in dataloader:
            gt_corner_mask = torch.stack(data[8]).to(device)
            gt_permutation = torch.stack(data[3]).to(device)
            outputs = forward_roof_batch(model, data, device, sorted_thr, nms_num)
            l_det = lossFunc(outputs["det_logits"].squeeze(1), gt_corner_mask)
            l_match = -outputs["sinkhorn_log_prob"][gt_permutation == 1].mean()
            l_edge_aux = compute_edge_aux_loss(
                outputs["edge_aux"], gt_permutation, outputs["valid_mask"],
                pos_weight=edge_aux_pos_weight, undirected=edge_aux_undirected,
            )
            loss = l_det + l_match + edge_aux_weight * l_edge_aux
            count = len(data[0])
            totals += totals.new_tensor([
                loss.item() * count, l_det.item() * count, l_match.item() * count, count,
            ])

            # Prediction uses detector candidates only, without GT alignment.
            predicted = module.predict(image=torch.stack(data[0]).to(device))
            polygons = permutations_to_polygons(
                predicted["permutation"], predicted["graph"], out="coco"
            )
            for image_id, image_polygons in zip(data[10], polygons):
                image_id = int(image_id)
                predictions_by_image[image_id] = [
                    single_annotation(image_id, [polygon]) for polygon in image_polygons
                ]

        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            dist.all_reduce(totals)
            gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
            dist.gather_object(predictions_by_image, gathered, dst=0)
            if gathered is not None:
                # DistributedSampler may repeat images to fill equal-sized shards.
                predictions_by_image = {}
                for rank_predictions in gathered:
                    predictions_by_image.update(rank_predictions)
        if not distributed or dist.get_rank() == 0:
            predictions = [annotation for annotations in predictions_by_image.values()
                           for annotation in annotations]
            with open(result_path, "w") as fp:
                json.dump(predictions, fp)
        return tuple((totals[:3] / totals[3].clamp_min(1)).tolist())
    finally:
        model.train(was_training)

if __name__ == '__main__':
    begin_time = time.time()
    currtime = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    
    tranform = A.Compose(
        [
            # A.RandomRotate90(p=1.),
            # # A.RandomBrightnessContrast(p=0.5),
            # # A.ColorJitter(),
            # # A.ToGray(p=0.4),
            # # A.GaussNoise(),
            # A.Normalize(
            #     mean=[0.0, 0.0, 0.0],
            #     std=[1.0, 1.0, 1.0],
            #     max_pixel_value=255.0
            # )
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
        keypoint_params=A.KeypointParams(format='yx', remove_invisible=False)
    )

    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, default="training/configs/train_roof_anchored_topology_bonai.yaml")
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--start_epoch', type=int, default=None,
                        help='Zero-based starting epoch; useful for weights-only checkpoints.')
    parser.add_argument('--job_id', type=str)

    args = parser.parse_args()
    
    with open(args.config_file, 'r') as f:
        config = yaml.safe_load(f)
    config = Box(config)
    experiment_name = currtime+'_'+config.experiment_name+'_'+args.job_id


    log_path = os.path.join('./outputs/logs/', experiment_name)
    writer = SummaryWriter(log_dir=log_path)


    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)  
    
    model = EdgeAugmentedRoofTopologyReasoner(
        feature_backbone_cfg=config.model.backbone,
        coord_backbone_cfg=config.model.backbone2,
        gnn_cfg=config.model.gnn,
        score_in_channels=config.model.score.params.in_channels,
        nms_num=config.model.nms,
        correction_radius=config.model.offset.correction_radius,
        sorted_nms_graph=config.model.get("sorted_nms_graph", 15),
        sinkhorn_iterations=config.model.sinkhorn_iterations,
        device=device,
        load_pretrained=config.model.get("load_pretrained", False),
        pretrained_model_path=config.model.get("pretrained_model_path", None),
        freeze_all=False,
    ).to(device)
    # print('model : ',model)
    # with torch.profiler.profile(
    # activities=[
    #     torch.profiler.ProfilerActivity.CPU,
    #     torch.profiler.ProfilerActivity.CUDA
    # ],
    # record_shapes=True,
    # with_stack=True,
    # profile_memory=True,
    # with_flops=True  # 可选
    # ) as prof:
    #     with torch.profiler.record_function("Model::Forward"):
    #         model(data)
    model = model.train()

    train_dataset = build_dataset_aug(
        annotation_name=config.data.train_data,
        cache_path=config.data.get("cache_path", "./datasets/bonai"),
        # cache_path=config.data.train_img_path,
        max_corner_points=config.data.max_corner_points,
        transform=tranform,
        dilation_kernel = config.data.dilation_kernel,
        exclude=getattr(config.data, "exclude_train", None),
        dataset_type = config.data.type
    )
    sample_train = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        sampler=sample_train,
        collate_fn=collate_fn,
        drop_last=True
    )

    val_dataset = build_dataset_aug(
        annotation_name=config.data.val_data,
        cache_path=config.data.get("cache_path", "./datasets/bonai"),
        # cache_path= config.data.train_img_path,
        max_corner_points=config.data.max_corner_points,
        # transform=False, 
        dilation_kernel = config.data.dilation_kernel,
        exclude=getattr(config.data, "exclude_val", None),
        dataset_type = config.data.type
    )
    sample_val = DistributedSampler(val_dataset, shuffle=False)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        sampler=sample_val,
        collate_fn=collate_fn,
        drop_last=False
    )
    if dist.get_rank() == 0:
        print("--------------------------------------")
        print(f'Begin training at {currtime}')
        print(f'expriment_name : {experiment_name}' )
        print(f'log_path : {log_path}')
        # print(f"rank: {rank}, world_size: {world_size}, device: {device}")
        print("train size: ", len(train_dataset))
        print("val size: ", len(val_dataset))
        print('config:  ', config)
        print("--------------------------------------")

    
    os.makedirs('./outputs/checkpoints/'+experiment_name, exist_ok=True)
    os.makedirs('./outputs/results/'+experiment_name, exist_ok=True)

    if config.train.optimizer == "Adam":
        # optimizer = Adam(
        #     model.parameters(),
        #     lr=config.train.lr,
        #     weight_decay=config.train.weight_decay,
        # )
        # Jointly train the feature and coordinate backbones, plus topology heads.
        optimizer = get_param_groups(model, lr=config.train.lr, weight_decay=config.train.weight_decay)
    else:
        raise NotImplementedError
    epoch_start = 0

    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            epoch_start = checkpoint.get('epoch', -1) + 1
        else:
            model.load_state_dict(checkpoint)
            if rank == 0:
                print('[Resume] Weights-only checkpoint: Adam and LR scheduler '
                      'restart from the current config.', flush=True)
        del checkpoint

    if args.start_epoch is not None:
        if args.start_epoch < 0 or args.start_epoch >= config.train.epochs:
            raise ValueError('--start_epoch must be in [0, train.epochs).')
        epoch_start = args.start_epoch
    if rank == 0 and args.checkpoint is not None:
        print(f'[Resume] Loaded {args.checkpoint}; starting epoch index '
              f'{epoch_start} (epoch {epoch_start + 1}/{config.train.epochs}).', flush=True)

    model = DDP(model,device_ids=[rank],find_unused_parameters=True)

    lr_scheduler = ReduceLROnPlateau(
        optimizer,
        **config.train.lr_scheduler.params,
    )
    pos_weight = torch.tensor([config.train.loss.params.omega]).to(device)
    lossFunc = BCEWithLogitsLoss(pos_weight=pos_weight)
    edge_aux_cfg = getattr(config.train.loss, "edge_aux", None)
    edge_aux_weight = float(getattr(edge_aux_cfg, "weight", 0.1)) if edge_aux_cfg is not None else 0.1
    edge_aux_pos_weight = getattr(edge_aux_cfg, "pos_weight", 20.0) if edge_aux_cfg is not None else 20.0
    edge_aux_undirected = bool(getattr(edge_aux_cfg, "undirected", True)) if edge_aux_cfg is not None else True

    epochs = config.train.epochs
    epochs_no_improve = 0
    best_train_loss = 1e10
    best_val_loss = 1e10



    for epoch in range(epoch_start,epochs):
        sample_train.set_epoch(epoch)

        avg_train_loss = []
        for i, data in enumerate(train_loader):
            # if i>10:
            #     break
            gt_corner_mask = torch.stack(data[8]).to(device)
            gt_permutation = torch.stack(data[3]).to(device)
            outputs = forward_roof_batch(
                model, data, device,
                sorted_thr=config.model.get("sorted_nms_graph", 15),
                nms_num=config.model.nms,
            )
            l_det = lossFunc(outputs["det_logits"].squeeze(1), gt_corner_mask)
            l_match = -outputs["sinkhorn_log_prob"][gt_permutation == 1].mean()
            l_edge_aux = compute_edge_aux_loss(
                outputs["edge_aux"],
                gt_permutation,
                outputs["valid_mask"],
                pos_weight=edge_aux_pos_weight,
                undirected=edge_aux_undirected,
            )
            # l_match1 = compute_connection_distance_matrix(gt_permutation,roof_vertices.to(device),graph.to(device),sinkhorn_scores.to(device), joint_mask)
            # loss = l_det + l_match + l_match1*1e-4
            loss = l_det + l_match + edge_aux_weight * l_edge_aux
            # if i>1:
            #     break
            # loss = l_match1


            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            avg_train_loss.append(loss.item())

            if dist.get_rank() == 0  and i % 5 == 0:
                # print("Epoch: {} | Iteration: {} | Loss: {} | det_loss: {} | match_loss: {}| new_loss: {}".format(epoch, i, loss.item(),l_det.item(),l_match.item(),l_match1.item()*1e-4))  
                print("Epoch: {} | Iteration: {} | Loss: {} | det_loss: {} | match_loss: {} | edge_aux_loss: {}".format(epoch, i, loss.item(),l_det.item(),l_match.item(),l_edge_aux.item()))
                writer.add_scalar("train_loss_each5iters", float(loss), epoch * len(train_loader) + i)
                writer.add_scalar("det_loss_each5iters", float(l_det), epoch * len(train_loader) + i)
                writer.add_scalar("match_loss_each5iters", float(l_match), epoch * len(train_loader) + i)
                writer.add_scalar("edge_aux_loss_each5iters", float(l_edge_aux), epoch * len(train_loader) + i)
                # writer.add_scalar("match_loss1_each5iters", float(l_match1), epoch * len(train_loader) + i)
                print(time.strftime("%Y%m%d_%H%M%S", time.localtime()))
            # break
        avg_train_loss=np.mean(avg_train_loss)
        lr_scheduler.step(avg_train_loss)


        result_path = './outputs/results/'+experiment_name+f'/epoch_{epoch}_test_result.json'
        # avg_val_loss,avg_val_loss_det, avg_val_loss_match, avg_val_loss_match1 = evaluate_nms(val_loader,model,lossFunc,result_path,joint_mask,device)
        avg_val_loss, avg_val_loss_det, avg_val_loss_match = evaluate_nms_edge_aux(
            val_loader, model, lossFunc, result_path, device,
            sorted_thr=config.model.get("sorted_nms_graph", 15),
            nms_num=config.model.nms, edge_aux_weight=edge_aux_weight,
            edge_aux_pos_weight=edge_aux_pos_weight,
            edge_aux_undirected=edge_aux_undirected,
        )

        if dist.get_rank() == 0:
            writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)
            writer.add_scalar('train_loss', avg_train_loss, epoch)
            writer.add_scalar('test_loss', avg_val_loss, epoch)
            writer.add_scalar('test_loss_det', avg_val_loss_det, epoch)
            writer.add_scalar('test_loss_match', avg_val_loss_match, epoch)
            # writer.add_scalar('test_loss_match1', avg_val_loss_match1, epoch)

            print("[INFO] EPOCH: {}/{}".format(epoch + 1, config.train.epochs))
            print("Train loss: {:.6f}".format(avg_train_loss))
            print("Test loss: {:.6f}".format(avg_val_loss))

        if dist.get_rank() == 0 and avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss
            print("Got a new best train loss. Saving model ...")
            epochs_no_improve = 0
            torch.save(model.module.state_dict(), './outputs/checkpoints/'+experiment_name+'/best_train_loss.pth')
        if dist.get_rank() == 0 and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print("Got a new best val loss. Saving model ...")
            # epochs_no_improve = 0
            torch.save(model.module.state_dict(), './outputs/checkpoints/'+experiment_name+'/best_val_loss.pth')
        

        if dist.get_rank() == 0 and epoch%15 == 0:
            print(f"Saving checkpoint at epoch {epoch}...")
            save_checkpoint(epoch, model, optimizer,'./outputs/checkpoints/'+experiment_name+f'/checkpoint_epoch_{epoch}.pth')
        epochs_no_improve += 1


        # if dist.get_rank() == 0:
        #     # compute_AP(result_path,config.data.val_data)
        #     if config.data.type == 'refine':
        #         compute_IoU_cIoU1(result_path,config.data.val_data)
        #     elif config.data.type == 'relabel':
        #         compute_IoU_cIoU(result_path,config.data.val_data)
        #     # compute_sAP(result_path,config.data.val_data)
                
        if dist.get_rank() == 0 and epochs_no_improve >= config.train.early_stop:
            print("Early stopping")
            break
        # break


    print("--------------------------------------")
    print("Training finished,testing...")
    # if dist.get_rank() == 0:
    #     # compute_AP(result_path,config.data.val_data)
    #     if config.data.type == 'refine':
    #         compute_IoU_cIoU1(result_path,config.data.val_data)
    #     elif config.data.type == 'relabel':
    #         compute_IoU_cIoU(result_path,config.data.val_data)
    #     # compute_sAP(result_path,config.data.val_data)
    print("--------------------------------------")


    writer.close()
    end_time = time.time()
    if dist.get_rank() == 0:
        print("Total time: {:.2f} minutes".format((end_time - begin_time) / 60))
