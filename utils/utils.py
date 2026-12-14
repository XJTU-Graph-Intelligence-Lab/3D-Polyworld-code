import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
import math


def scores_to_permutations(scores):
    """
    Input a batched array of scores and returns the hungarian optimized
    permutation matrices.
    """
    B, N, N = scores.shape
    # keep device for returning tensor on same device
    device = scores.device
    scores_np = scores.detach().cpu().numpy()
    perm = np.zeros_like(scores_np)
    for b in range(B):
        arr = scores_np[b]
        # sanitize invalid numeric entries to avoid hungarian failure
        if not np.all(np.isfinite(arr)):
            # replace nan/inf with large negative so they won't be picked
            arr = np.nan_to_num(arr, nan=-1e6, posinf=1e6, neginf=-1e6)
            scores_np[b] = arr
            print(f"[scores_to_permutations] Warning: non-finite entries found in scores batch {b}; replaced with large finite numbers.")
        r, c = linear_sum_assignment(-arr)
        perm[b, r, c] = 1
    return torch.tensor(perm, device=device)

def scores_to_permutations_dust(scores):
    """
    Input a batched array of scores and returns the hungarian optimized
    permutation matrices.
    """
    B, N, M = scores.shape
    device = scores.device

    alpha = torch.tensor(3).to(device)
    bins0 = alpha.expand(B, N, 1).to(device)
    bins1 = alpha.expand(B, 1, M).to(device)
    alpha = alpha.expand(B, 1, 1).to(device)

    couplings = torch.cat([torch.cat([scores, bins0], -1),
                           torch.cat([bins1, alpha], -1)], 1)
    

    couplings = couplings.detach().cpu().numpy()
    perm = np.zeros_like(couplings)
    for b in range(B):
        r, c = linear_sum_assignment(-couplings[b])
        perm[b, r, c] = 1
    return torch.tensor(perm)

def log_sinkhorn_iterations(Z: torch.Tensor, log_mu: torch.Tensor, log_nu: torch.Tensor, iters: int) -> torch.Tensor:
    """Perform Sinkhorn Normalization in Log-space for stability"""
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)
    return Z + u.unsqueeze(2) + v.unsqueeze(1)

def log_optimal_transport(scores: torch.Tensor, iters: int, device) -> torch.Tensor:
    """Perform Differentiable Optimal Transport in Log-space for stability"""
    # scores = alpha * scores
    b, m, n = scores.shape
    one = scores.new_tensor(1)
    ms, ns = (m * one).to(scores), (n * one).to(scores)

    log_mu = -torch.tensor(m).to(scores).log().expand([m]).expand(b, -1)
    log_nu = -torch.tensor(n).to(scores).log().expand([n]).expand(b, -1)

    log_mu, log_nu = log_mu.to(device), log_nu.to(device)

    Z = log_sinkhorn_iterations(scores, log_mu, log_nu, iters)
    norm = -ns.log()
    Z = Z - norm  # multiply probabilities by M+N
    return Z

def log_optimal_transport_dust(scores: torch.Tensor, iters: int, device) -> torch.Tensor:
    """Perform Differentiable Optimal Transport in Log-space for stability"""
    # scores = alpha * scores
    b, m, n = scores.shape
    one = scores.new_tensor(1)
    ms, ns = (m * one).to(scores), (n * one).to(scores)
    
    alpha = torch.tensor(3).to(device)
    bins0 = alpha.expand(b, m, 1).to(device)
    bins1 = alpha.expand(b, 1, n).to(device)
    alpha = alpha.expand(b, 1, 1).to(device)

    couplings = torch.cat([torch.cat([scores, bins0], -1),
                           torch.cat([bins1, alpha], -1)], 1)
    norm = (ms+ns).log()
    log_mu = torch.cat([norm.expand(m), ns.log()[None] + norm])
    log_nu = torch.cat([norm.expand(n), ms.log()[None] + norm])
    log_mu, log_nu = log_mu[None].expand(b, -1), log_nu[None].expand(b, -1)

    # log_mu = -torch.tensor(m).to(scores).log().expand([m]).expand(b, -1)
    # log_nu = -torch.tensor(n).to(scores).log().expand([n]).expand(b, -1)

    log_mu, log_nu = log_mu.to(device), log_nu.to(device)

    Z = log_sinkhorn_iterations(couplings, log_mu, log_nu, iters)
    # norm = -ns.log()
    Z = Z - norm  # multiply probabilities by M+N
    return Z

def bubble_merge(poly):
    s = 0
    P = len(poly)
    while s < P:
        head = poly[s][-1]

        t = s+1
        while t < P:
            tail = poly[t][0]
            if head == tail:
                poly[s] = poly[s] + poly[t][1:]
                del poly[t]
                poly = bubble_merge(poly)
                P = len(poly)
            t += 1
        s += 1
    return poly

def permutations_to_polygons(perm, graph, out="torch"):
    B, N, N = perm.shape
    diag = torch.logical_not(perm[:, range(N), range(N)])

    # 去除掉自己跟自己连的点，剩余的点都和其他点构成一个边
    # 通过冒泡把能合并的边合并
    # 问题是不一定构成闭环

    batch = []
    for b in range(B):
        b_perm = perm[b]
        b_graph = graph[b]
        b_diag = diag[b]

        idx = torch.arange(N, device=b_diag.device)[b_diag]

        if idx.shape[0] > 0:

            # If there are vertices in the batch

            b_perm = b_perm[idx, :]
            b_graph = b_graph[idx, :].long()
            b_perm = b_perm[:, idx]

            first = torch.arange(idx.shape[0]).unsqueeze(1)
            second = torch.argmax(b_perm, dim=1).unsqueeze(1).cpu()

            polygons_idx = torch.cat((first, second), dim=1).tolist()
            polygons_idx = bubble_merge(polygons_idx)
            polygons_idx = sorted(polygons_idx, key=lambda x: x[0], reverse=True)
            polygons_idx = bubble_merge(polygons_idx)

            #### 去除不能构成多边形
            polygons_idx = [
                p_idx
                for p_idx in polygons_idx
                if (p_idx[0] == p_idx[-1]) and (len(p_idx) > 3)
            ]
            # print(polygons_idx)

            batch_poly = []
            for p_idx in polygons_idx:

                if out == "torch":

                    batch_poly.append(b_graph[p_idx, :])
                elif out == "numpy":
                    batch_poly.append(b_graph[p_idx, :].detach().cpu().numpy())
                elif out == "list":
                    g = b_graph[p_idx, :]  # 如果图像进行尺寸变换需要对坐标进行变换
                    g[:, 0] = -g[:, 0]
                    g = torch.fliplr(g)
                    batch_poly.append(g.tolist())
                elif out == "coco":
                    g = b_graph[p_idx, :]  # 如果图像进行尺寸变换需要对坐标进行变换
                    g = torch.fliplr(g)
                    batch_poly.append(g.view(-1).tolist())
                else:
                    print("Indicate a valid output polygon format")
                    exit()

            batch.append(batch_poly)

        else:
            # If the batch has no vertices
            batch.append([])

    return batch