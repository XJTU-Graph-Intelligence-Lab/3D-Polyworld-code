import torch
import numpy as np
import json
import math


def bounding_box_from_points(points):
    points = np.array(points).flatten()
    even_locations = np.arange(points.shape[0] / 2) * 2
    odd_locations = even_locations + 1
    X = np.take(points, even_locations.tolist())
    Y = np.take(points, odd_locations.tolist())
    bbox = [X.min(), Y.min(), X.max() - X.min(), Y.max() - Y.min()]
    bbox = [int(b) for b in bbox]
    return bbox


def single_annotation(image_id, poly):
    _result = {}
    _result["image_id"] = int(image_id)
    _result["category_id"] = 1
    _result["score"] = 1
    _result["segmentation"] = poly
    _result["bbox"] = bounding_box_from_points(_result["segmentation"])
    return _result

# def evaluate(dataloader,model,lossFunc,result_path,device):
#     predictions = []
#     with torch.no_grad():
#         avg_val_loss = []
#         for i, data in enumerate(dataloader):
#             gt_corner_mask = torch.stack(data[8]).to(device)
#             gt_permutation = torch.stack(data[3]).to(device)
#             idx = torch.stack(data[10]).to(device)

#             vertex_mask,sinkhorn_scores,poly= model.module.evaluation(data)
#             l_det = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
#             l_match = -torch.mean(torch.masked_select(sinkhorn_scores, gt_permutation == 1))
#             loss = l_det + l_match
#             for i, pp in enumerate(poly):
#                 # print(idx[i])
#                 for p in pp:
#                     predictions.append(single_annotation(idx[i], [p]))

#             avg_val_loss.append(loss.item())

#         avg_val_loss = np.mean(avg_val_loss)
#     fp = open(result_path, "w")
#     fp.write(json.dumps(predictions))
#     fp.close()
#     return avg_val_loss

def evaluate(dataloader,model,lossFunc,result_path,device):
    predictions = []
    with torch.no_grad():
        avg_val_loss = []
        for i, data in enumerate(dataloader):
            gt_corner_mask = torch.stack(data[8]).to(device)
            gt_permutation = torch.stack(data[3]).to(device)

            vertex_mask,sinkhorn_scores= model(data)
            l_det = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            l_match = -torch.mean(torch.masked_select(sinkhorn_scores, gt_permutation == 1))
            loss = l_det + l_match
            avg_val_loss.append(loss.item())
        avg_val_loss = np.mean(avg_val_loss)

        for i, data in enumerate(dataloader):
             idx = torch.stack(data[10]).to(device)
             _,_,poly = model.module.predict(data)
             for i, pp in enumerate(poly):
                for p in pp:
                    predictions.append(single_annotation(idx[i], [p]))

    fp = open(result_path, "w")
    fp.write(json.dumps(predictions))
    fp.close()
    return avg_val_loss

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
    new_loss = torch.mean(torch.diagonal(torch.exp(sinkhorn_scores)@dist_reordered, dim1=1,dim2=2).mean(dim=1)) 
    # 只保留连接矩阵为 1 的距离
    # dist = dist * conn_mat  # [B, N, N]，无连接的变为0
    # dist =  conn_mat 

    return new_loss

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

def evaluate_nms(dataloader,model,lossFunc,result_path,joint_mask,device):
    predictions = []
    with torch.no_grad():
        avg_val_loss = []
        avg_val_loss_det = []
        avg_val_loss_match = []
        # avg_val_loss_match1 = []
        for i, data in enumerate(dataloader):
            # if i>10:
            #     break
            gt_corner_mask = torch.stack(data[8]).to(device)
            gt_permutation = torch.stack(data[3]).to(device)
            roof_vertices = data[1]
            # vertex_mask,sinkhorn_scores,match_paddings,graph = model(data)
            # row_mask = match_paddings.unsqueeze(2)  
            # col_mask = match_paddings.unsqueeze(1)
            # joint_mask = row_mask & col_mask  
            vertex_mask,sinkhorn_scores,joint_mask,graph,_ = model(data)
            roof_vertices = pad_gt_with_pred(roof_vertices, graph)
            # gt_permutation = torch.logical_and(gt_permutation, joint_mask)
 
            l_det = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            l_match = -torch.mean(torch.masked_select(sinkhorn_scores, gt_permutation == 1))
            # l_match1 = compute_connection_distance_matrix(gt_permutation,roof_vertices.to(device),graph.to(device),sinkhorn_scores.to(device), joint_mask)
            # loss = l_det + l_match + l_match1*1e-4
            loss = l_det + l_match
            # loss = l_match1
            avg_val_loss.append(loss.item())
            avg_val_loss_det.append(l_det.item())
            avg_val_loss_match.append(l_match.item())
            # avg_val_loss_match1.append(l_match1.item())
        avg_val_loss = np.mean(avg_val_loss)
        avg_val_loss_det = np.mean(avg_val_loss_det)
        avg_val_loss_match = np.mean(avg_val_loss_match)
        # avg_val_loss_match1 = np.mean(avg_val_loss_match1)

        for i, data in enumerate(dataloader):
             idx = torch.stack(data[10]).to(device)
             _,_,poly = model.module.predict(data)
             for i, pp in enumerate(poly):
                for p in pp:
                    predictions.append(single_annotation(idx[i], [p]))

    fp = open(result_path, "w")
    fp.write(json.dumps(predictions))
    fp.close()
    # return avg_val_loss, avg_val_loss_det, avg_val_loss_match, avg_val_loss_match1
    return avg_val_loss, avg_val_loss_det, avg_val_loss_match

def evaluate_nms_cl_HK(dataloader,model,lossFunc,result_path,joint_mask,device):
    predictions = []
    with torch.no_grad():
        avg_val_loss = []
        avg_val_loss_det = []
        avg_val_loss_match = []
        # avg_val_loss_match1 = []
        for i, data in enumerate(dataloader):
            # if i>10:
            #     break
            gt_corner_mask = torch.stack(data[8]).to(device)
            gt_permutation = torch.stack(data[3]).to(device)
            roof_vertices = data[1]
            # vertex_mask,sinkhorn_scores,match_paddings,graph = model(data)
            # row_mask = match_paddings.unsqueeze(2)  
            # col_mask = match_paddings.unsqueeze(1)
            # joint_mask = row_mask & col_mask  
            vertex_mask,sinkhorn_scores,joint_mask,graph,_ = model(data,1)
            roof_vertices = pad_gt_with_pred(roof_vertices, graph)
            # gt_permutation = torch.logical_and(gt_permutation, joint_mask)
 
            l_det = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            l_match = -torch.mean(torch.masked_select(sinkhorn_scores, gt_permutation == 1))
            # l_match1 = compute_connection_distance_matrix(gt_permutation,roof_vertices.to(device),graph.to(device),sinkhorn_scores.to(device), joint_mask)
            # loss = l_det + l_match + l_match1*1e-4
            loss = l_det + l_match
            # loss = l_match
            # loss = l_match1
            avg_val_loss.append(loss.item())
            avg_val_loss_det.append(l_det.item())
            avg_val_loss_match.append(l_match.item())
            # avg_val_loss_match1.append(l_match1.item())
            # break
        avg_val_loss = np.mean(avg_val_loss)
        avg_val_loss_det = np.mean(avg_val_loss_det)
        avg_val_loss_match = np.mean(avg_val_loss_match)
        # avg_val_loss_match1 = np.mean(avg_val_loss_match1)

        for i, data in enumerate(dataloader):
             idx = torch.stack(data[10]).to(device)
             _,_,poly,_ = model.module.predict(data)
            #  _,_,poly,_ = model.predict(data)
             for i, pp in enumerate(poly):
                for p in pp:
                    predictions.append(single_annotation(idx[i], [p]))

    fp = open(result_path, "w")
    fp.write(json.dumps(predictions))
    fp.close()
    # return avg_val_loss, avg_val_loss_det, avg_val_loss_match, avg_val_loss_match1
    return avg_val_loss, avg_val_loss_det, avg_val_loss_match


def evaluate_det(dataloader,model,lossFunc,device):

    with torch.no_grad():
        avg_val_loss = []
        for i, data in enumerate(dataloader):
            image = torch.stack(data[0]).to(device) 
            gt_corner_mask = torch.stack(data[8]).to(device)
            _,vertex_mask= model(image)
            loss = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            avg_val_loss.append(loss.item())

        avg_val_loss = np.mean(avg_val_loss)

    return avg_val_loss


def evaluate_det_foot(dataloader,model,lossFunc,device):

    with torch.no_grad():
        avg_val_loss = []
        for i, data in enumerate(dataloader):
            image = torch.stack(data[0]).to(device) 
            gt_corner_mask = torch.stack(data[9]).to(device)
            _,vertex_mask= model(image)
            loss = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            avg_val_loss.append(loss.item())

        avg_val_loss = np.mean(avg_val_loss)

    return avg_val_loss

def angle_between_points(A, B, C, batch=False): ### 计算夹角
    d = 2 if batch else 1
    AB = A - B
    BC = C - B
    epsilon = 3e-8

    AB_mag = torch.norm(AB, dim=d) + epsilon
    BC_mag = torch.norm(BC, dim=d) + epsilon

    dot_product = torch.sum(AB * BC, dim=d)
    cos_theta = dot_product / (AB_mag * BC_mag)

    zero_mask = (AB_mag <= epsilon) | (BC_mag <= epsilon)
    theta = torch.acos(torch.clamp(cos_theta, -1 + epsilon, 1 - epsilon))
    theta[zero_mask] = 0

    return theta

def soft_winding_number(pred_polys, img_size, lam, device):
    B = len(pred_polys)
    pred_mask = torch.zeros((B, img_size, img_size)).to(device)  #

    x = torch.arange(img_size)
    y = torch.arange(img_size)
    xx, yy = torch.meshgrid(x, y, indexing="xy")

    pixel_coords = torch.stack([yy, xx], dim=-1).float()

    for b in range(B):
        try:
            K = len(pred_polys[b])
            start = [x[:-1,:] for x in pred_polys[b]]
            end = [x[1:,:] for x in pred_polys[b]]

            vertices_start = torch.vstack(start).float().unsqueeze(1)
            vertices_end = torch.vstack(end).float().unsqueeze(1)
            pairs = torch.cat([vertices_start,vertices_end],dim = 1) # 所有多边形的相邻顶点对  
            

            pairs_repeated = pairs.repeat_interleave(img_size * img_size, dim=0) # E*S^2,2,2

            pixel_coords_angle = (
                pixel_coords.repeat(pairs.shape[0], 1, 1)
                .view(pairs.shape[0] * img_size * img_size, 1, 2)
                .to(device)
            )
            concatenated = torch.cat([pairs_repeated, pixel_coords_angle], dim=1)

            ones = torch.ones(pairs.shape[0] * img_size * img_size, 3, 1).to(
                device
            )  
            output = torch.cat((concatenated, ones), dim=2)

            det = torch.det(output)

            angles = angle_between_points(
                pairs_repeated[:, 0],
                pixel_coords_angle.view(pairs.shape[0] * img_size * img_size, 2),
                pairs_repeated[:, 1],
                batch=False,
            ) # 返回弧度
            w = (lam * det) / (1 + torch.abs(det * lam))
            w = w * angles
            w = w.view(pairs.shape[0], img_size, img_size)

            w = w.sum(dim=0)/(-math.pi*2)

            pred_mask[b] = w
        except Exception as e:
            print(e)
    
    return torch.abs(pred_mask)

def iou_loss(pred_masks, target_masks):
    pred_masks = torch.clamp(pred_masks, min=0, max=1)

    intersection = (pred_masks * target_masks).sum(dim=(1, 2))
    union = (pred_masks + target_masks - pred_masks * target_masks).sum(dim=(1, 2))
    iou = intersection / union
    iou_loss = 1 - iou
    return iou_loss.mean()
def evaluate_nms_crowdAI(dataloader,model,lossFunc,result_path,device):
    predictions = []
    with torch.no_grad():
        avg_val_loss = []
        avg_val_loss_det = []
        avg_val_loss_match = []
        # avg_val_loss_match1 = []
        # avg_val_loss_seg = []
        for i, data in enumerate(dataloader):
            gt_corner_mask = torch.stack(data[4]).to(device)
            gt_permutation = torch.stack(data[1]).to(device)
            gt_masks = torch.stack(data[5]).to(device) 
            # roof_vertices = data[2]
            # vertex_mask,sinkhorn_scores,match_paddings,graph = model(data)
            # row_mask = match_paddings.unsqueeze(2)  
            # col_mask = match_paddings.unsqueeze(1)
            # joint_mask = row_mask & col_mask  
            vertex_mask,sinkhorn_scores,joint_mask,graph,pred_polys = model(data)
            # vertex_mask,sinkhorn_scores,joint_mask,graph,_ = model(data,1)
            # roof_vertices = pad_gt_with_pred(roof_vertices, graph)
            # pred_masks = soft_winding_number(pred_polys,320,1000,device)
            gt_permutation = torch.logical_and(gt_permutation, joint_mask)
 
            l_det = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            l_match = -torch.mean(torch.masked_select(sinkhorn_scores, gt_permutation == 1))
            # l_seg = iou_loss(pred_masks, gt_masks)
            # l_match1 = compute_connection_distance_matrix(gt_permutation,roof_vertices.to(device),graph.to(device),sinkhorn_scores.to(device), joint_mask)
            # loss = l_det + l_match + l_match1*1e-4
            loss = l_det + l_match
            # loss = l_match + l_det + l_seg
            avg_val_loss.append(loss.item())
            avg_val_loss_det.append(l_det.item())
            avg_val_loss_match.append(l_match.item())
            # avg_val_loss_seg.append(l_seg.item())
            # avg_val_loss_match1.append(l_match1.item())
            # if i>1:
            #     break
        avg_val_loss = np.mean(avg_val_loss)
        avg_val_loss_det = np.mean(avg_val_loss_det)
        avg_val_loss_match = np.mean(avg_val_loss_match)
        # avg_val_loss_seg = np.mean(avg_val_loss_seg)
        # avg_val_loss_match1 = np.mean(avg_val_loss_match1)

        for i, data in enumerate(dataloader):
            #  print(data[-2])
             idx = torch.stack(data[-2]).to(device)

             _,_,poly = model.module.predict(data)
             for i, pp in enumerate(poly):
                for p in pp:
                    predictions.append(single_annotation(idx[i], [p]))

    fp = open(result_path, "w")
    fp.write(json.dumps(predictions))
    fp.close()
    # return avg_val_loss, avg_val_loss_det, avg_val_loss_match, avg_val_loss_match1
    return avg_val_loss,  avg_val_loss_det, avg_val_loss_match

def evaluate_nms_crowdAI_cl(dataloader,model,lossFunc,result_path,device):
    predictions = []
    with torch.no_grad():
        avg_val_loss = []
        avg_val_loss_det = []
        avg_val_loss_match = []
        # avg_val_loss_match1 = []
        # avg_val_loss_seg = []
        for i, data in enumerate(dataloader):
            gt_corner_mask = torch.stack(data[4]).to(device)
            gt_permutation = torch.stack(data[1]).to(device)
            gt_masks = torch.stack(data[5]).to(device) 
            # roof_vertices = data[2]
            # vertex_mask,sinkhorn_scores,match_paddings,graph = model(data)
            # row_mask = match_paddings.unsqueeze(2)  
            # col_mask = match_paddings.unsqueeze(1)
            # joint_mask = row_mask & col_mask  
            vertex_mask,sinkhorn_scores,joint_mask,graph,pred_polys = model(data, 0)
            # vertex_mask,sinkhorn_scores,joint_mask,graph,_ = model(data,1)
            # roof_vertices = pad_gt_with_pred(roof_vertices, graph)
            # pred_masks = soft_winding_number(pred_polys,320,1000,device)
            gt_permutation = torch.logical_and(gt_permutation, joint_mask)
 
            l_det = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            l_match = -torch.mean(torch.masked_select(sinkhorn_scores, gt_permutation == 1))
            # l_seg = iou_loss(pred_masks, gt_masks)
            # l_match1 = compute_connection_distance_matrix(gt_permutation,roof_vertices.to(device),graph.to(device),sinkhorn_scores.to(device), joint_mask)
            # loss = l_det + l_match + l_match1*1e-4
            loss = l_det + l_match
            # loss = l_match + l_det + l_seg
            avg_val_loss.append(loss.item())
            avg_val_loss_det.append(l_det.item())
            avg_val_loss_match.append(l_match.item())
            # avg_val_loss_seg.append(l_seg.item())
            # avg_val_loss_match1.append(l_match1.item())

        avg_val_loss = np.mean(avg_val_loss)
        avg_val_loss_det = np.mean(avg_val_loss_det)
        avg_val_loss_match = np.mean(avg_val_loss_match)
        # avg_val_loss_seg = np.mean(avg_val_loss_seg)
        # avg_val_loss_match1 = np.mean(avg_val_loss_match1)

        for i, data in enumerate(dataloader):
            #  print(data[-2])
            idx = torch.stack(data[-2]).to(device)

            _,_,poly,_ = model.module.predict(data)
            for i, pp in enumerate(poly):
                for p in pp:
                    predictions.append(single_annotation(idx[i], [p]))

    fp = open(result_path, "w")
    fp.write(json.dumps(predictions))
    fp.close()
    # return avg_val_loss, avg_val_loss_det, avg_val_loss_match, avg_val_loss_match1
    return avg_val_loss,  avg_val_loss_det, avg_val_loss_match



def evaluate_polyworld_r2u2sam_crowdAI(dataloader,model,lossFunc,result_path,device):
    predictions = []
    with torch.no_grad():
        avg_val_loss = []
        avg_val_loss_det = []
        avg_val_loss_match = []
        # avg_val_loss_match1 = []
        # avg_val_loss_seg = []
        for i, data in enumerate(dataloader):
            gt_corner_mask = torch.stack(data[4]).to(device)
            gt_permutation = torch.stack(data[1]).to(device)
            gt_masks = torch.stack(data[5]).to(device) 
            # roof_vertices = data[2]
            # vertex_mask,sinkhorn_scores,match_paddings,graph = model(data)
            # row_mask = match_paddings.unsqueeze(2)  
            # col_mask = match_paddings.unsqueeze(1)
            # joint_mask = row_mask & col_mask  
            vertex_mask,sinkhorn_scores,graph,pred_polys = model(data)
            # vertex_mask,sinkhorn_scores,joint_mask,graph,_ = model(data,1)
            # roof_vertices = pad_gt_with_pred(roof_vertices, graph)
            # pred_masks = soft_winding_number(pred_polys,320,1000,device)
            # gt_permutation = torch.logical_and(gt_permutation, joint_mask)
 
            l_det = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            l_match = -torch.mean(torch.masked_select(sinkhorn_scores, gt_permutation == 1))
            # l_seg = iou_loss(pred_masks, gt_masks)
            # l_match1 = compute_connection_distance_matrix(gt_permutation,roof_vertices.to(device),graph.to(device),sinkhorn_scores.to(device), joint_mask)
            # loss = l_det + l_match + l_match1*1e-4
            loss = l_det + l_match
            # loss = l_match + l_det + l_seg
            avg_val_loss.append(loss.item())
            avg_val_loss_det.append(l_det.item())
            avg_val_loss_match.append(l_match.item())
            # avg_val_loss_seg.append(l_seg.item())
            # avg_val_loss_match1.append(l_match1.item())
            # if i>1:
            #     break
        avg_val_loss = np.mean(avg_val_loss)
        avg_val_loss_det = np.mean(avg_val_loss_det)
        avg_val_loss_match = np.mean(avg_val_loss_match)
        # avg_val_loss_seg = np.mean(avg_val_loss_seg)
        # avg_val_loss_match1 = np.mean(avg_val_loss_match1)

        for i, data in enumerate(dataloader):
            #  print(data[-2])
             idx = torch.stack(data[-2]).to(device)

             _,_,poly = model.module.predict(data)
             for i, pp in enumerate(poly):
                for p in pp:
                    predictions.append(single_annotation(idx[i], [p]))

    fp = open(result_path, "w")
    fp.write(json.dumps(predictions))
    fp.close()
    # return avg_val_loss, avg_val_loss_det, avg_val_loss_match, avg_val_loss_match1
    return avg_val_loss,  avg_val_loss_det, avg_val_loss_match


def evaluate_nms_cl_BONAI_gradual(dataloader,model,lossFunc,result_path,joint_mask,device,p):
    predictions = []
    with torch.no_grad():
        avg_val_loss = []
        avg_val_loss_det = []
        avg_val_loss_match = []
        # avg_val_loss_match1 = []
        for i, data in enumerate(dataloader):
            # if i>10:
            #     break
            gt_corner_mask = torch.stack(data[8]).to(device)
            gt_permutation = torch.stack(data[3]).to(device)
            roof_vertices = data[1]
            # vertex_mask,sinkhorn_scores,match_paddings,graph = model(data)
            # row_mask = match_paddings.unsqueeze(2)  
            # col_mask = match_paddings.unsqueeze(1)
            # joint_mask = row_mask & col_mask  
            vertex_mask,sinkhorn_scores,joint_mask,graph,_ = model(data,p)
            roof_vertices = pad_gt_with_pred(roof_vertices, graph)
            # gt_permutation = torch.logical_and(gt_permutation, joint_mask)
 
            l_det = lossFunc(vertex_mask.squeeze(1), gt_corner_mask)
            l_match = -torch.mean(torch.masked_select(sinkhorn_scores, gt_permutation == 1))
            # l_match1 = compute_connection_distance_matrix(gt_permutation,roof_vertices.to(device),graph.to(device),sinkhorn_scores.to(device), joint_mask)
            # loss = l_det + l_match + l_match1*1e-4
            loss = l_det + l_match
            # loss = l_match1
            avg_val_loss.append(loss.item())
            avg_val_loss_det.append(l_det.item())
            avg_val_loss_match.append(l_match.item())
            # avg_val_loss_match1.append(l_match1.item())
        avg_val_loss = np.mean(avg_val_loss)
        avg_val_loss_det = np.mean(avg_val_loss_det)
        avg_val_loss_match = np.mean(avg_val_loss_match)
        # avg_val_loss_match1 = np.mean(avg_val_loss_match1)

        for i, data in enumerate(dataloader):
             idx = torch.stack(data[10]).to(device)
             _,_,poly,_ = model.module.predict(data)
            #  _,_,poly,_ = model.predict(data)
             for i, pp in enumerate(poly):
                for p in pp:
                    predictions.append(single_annotation(idx[i], [p]))

    fp = open(result_path, "w")
    fp.write(json.dumps(predictions))
    fp.close()
    # return avg_val_loss, avg_val_loss_det, avg_val_loss_match, avg_val_loss_match1
    return avg_val_loss, avg_val_loss_det, avg_val_loss_match