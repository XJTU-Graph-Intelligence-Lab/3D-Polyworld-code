import torch.nn as nn
import torch
from scipy.spatial import KDTree


class NonMaxSuppression(nn.Module):
    def __init__(self, n_peaks=512,mode='merge'):
        super(NonMaxSuppression, self).__init__()
        self.k = 3  # kernel
        self.p = 1  # padding
        self.s = 1  # stride
        self.center_idx = self.k**2 // 2
        self.sigmoid = nn.Sigmoid()
        self.unfold = nn.Unfold(kernel_size=self.k, padding=self.p, stride=self.s)
        self.n_peaks = n_peaks
        # self.mode = mode
        self.mode = None
    
    def sample_peaks_merge(self, x):
        B, _, H, W = x.shape
        
        graph_mask = torch.zeros_like(x)

        graph = torch.zeros(B, self.n_peaks, 2, dtype=torch.int64, device=x.device)
        paddings = torch.ones(B, self.n_peaks, dtype=torch.bool, device=x.device)  # 全部为True

        for b in range(B):
            x_b = x[b, 0]
            topk_values,idx = torch.topk(x_b.flatten(), 4 * self.n_peaks)
            idx_i = torch.div(idx, W, rounding_mode="floor")
            idx_j = idx % W
            idx = torch.cat((idx_i.unsqueeze(1), idx_j.unsqueeze(1)), dim=1)
            tree = KDTree(idx.detach().cpu().numpy())
            index = tree.query_ball_point(idx.detach().cpu().numpy(), r=3)# 列表[每个点的邻居列表（包括自己，按照从小到大的顺序）]
            # print(index)
            # print(len(index))
            set_point = []
            delete_point = set()
            for p in range(len(index)):

                if p not in delete_point:
                    neighbors = index[p]
                    prob_in_group = topk_values[neighbors]
                    best_in_group = neighbors[torch.argmax(prob_in_group)]
                    set_point.append(best_in_group)
                    delete_point.update(neighbors)
                    
            selected_indices = torch.tensor(set_point, device=x.device)
            if len(selected_indices) >= self.n_peaks:
                # 按概率排序并取前128
                sorted_indices = selected_indices[torch.argsort(-topk_values[selected_indices])]
                final_indices = sorted_indices[:self.n_peaks]
            else:
                # 如果去重后不足128，用概率最高的点填充（尽管可能有重复）
                # print(f"Warning: Only {len(selected_indices)} unique peaks found, padding with duplicates.")
                # print('selected_indices',selected_indices)
                # print('topk_values',topk_values[selected_indices])
                # 打印坐标
                
                
                final_indices = selected_indices
                while len(final_indices) < self.n_peaks:
                    final_indices = torch.cat([final_indices, selected_indices[:self.n_peaks - len(final_indices)]])
            
   
            graph[b] = idx[final_indices]
            graph_mask[b, 0, graph[b, :, 0], graph[b, :, 1]] = 1
            # print('topk_values',topk_values[selected_indices])
            
        return graph,graph_mask, paddings
    
    def sample_peaks(self, x):
        B, _, H, W = x.shape
        # print(x.shape)
        graph_mask = torch.zeros_like(x)
        graph = torch.zeros(B, self.n_peaks, 2, dtype=torch.int64, device=x.device)
        paddings = torch.ones(B, self.n_peaks, dtype=torch.bool, device=x.device)  # 全部为True
        for b in range(B):
            x_b = x[b, 0]
            topk_values,idx = torch.topk(x_b.flatten(), self.n_peaks)
            # print('topk',topk_values)
            idx_i = torch.div(idx, W, rounding_mode="floor")
            idx_j = idx % W
            idx = torch.cat((idx_i.unsqueeze(1), idx_j.unsqueeze(1)), dim=1)
            graph[b] = idx
            graph_mask[b, 0, graph[b, :, 0], graph[b, :, 1]] = 1
        return graph,graph_mask, paddings
    
    def forward(self, mask):
        B, C, H, W = mask.shape
        x = self.sigmoid(mask)

        # Prepare filter
        f = self.unfold(x).view(B, self.k**2, H, W)
        f = torch.argmax(f, dim=1).unsqueeze(1)
        f = (f == self.center_idx).float()

        # Apply filter
        x = x * f
        # print(x.shape)

        if self.mode == 'merge':
            graph,graph_mask,paddings = self.sample_peaks_merge(x)
        else:
            graph,graph_mask,paddings = self.sample_peaks(x)
        
        return x, graph,graph_mask,paddings