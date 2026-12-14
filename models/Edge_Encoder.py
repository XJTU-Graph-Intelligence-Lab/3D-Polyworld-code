import torch
import torch.nn as nn
import torch.nn.functional as F

class EdgeFeatureEncoder(nn.Module):
    def __init__(self, in_channels, edge_dim, num_samples=8):
        """
        Args:
            in_channels: feature map的通道数F
            edge_dim: 输出边特征维度（通常等于in_channels或指定值）
            num_samples: 每条边采样点数K
        """
        super().__init__()
        self.K = num_samples
        self.F = in_channels
        
        # K个采样点特征 -> 边特征
        self.edge_mlp = nn.Sequential(
            nn.Linear(self.K * self.F, edge_dim),
            nn.ReLU(inplace=True),
            nn.Linear(edge_dim, edge_dim)
        )
        
    def forward(self, feat_map, src_coords, dst_coords):
        """
        Args:
            feat_map: (B, F, H, W) 输入特征图
            src_coords: (B, N, 2) 源坐标
            dst_coords: (B, N, 2) 目标坐标
            
        Returns:
            edge_feat: (B, N, N, edge_dim) 边特征张量
        """
        B, D, H, W = feat_map.shape
        N = src_coords.shape[1]
        device = feat_map.device
        
        # Step 1: 坐标归一化到[-1,1]（grid_sample要求）
        # 如果coords已经是归一化坐标，跳过；如果是像素坐标，转换：
        if src_coords.abs().max() > 1.0:
            src_coords_norm = src_coords.clone()
            src_coords_norm[..., 0] = 2.0 * src_coords[..., 0] / (W - 1) - 1.0  # x
            src_coords_norm[..., 1] = 2.0 * src_coords[..., 1] / (H - 1) - 1.0  # y
        else:
            src_coords_norm = src_coords

        if dst_coords.abs().max() > 1.0:
            dst_coords_norm = dst_coords.clone()
            dst_coords_norm[..., 0] = 2.0 * dst_coords[..., 0] / (W - 1) - 1.0  # x
            dst_coords_norm[..., 1] = 2.0 * dst_coords[..., 1] / (H - 1) - 1.0  # y
        else:
            dst_coords_norm = dst_coords
        
        # Step 2: 构建所有边：N×N对起点和终点
        # src_coords: (B, N, N, 2), dst_coords: (B, N, N, 2)
        src = src_coords_norm.unsqueeze(2).expand(B, N, N, 2)   # (B,N,1,2) -> (B,N,N,2)
        dst = dst_coords_norm.unsqueeze(1).expand(B, N, N, 2)   # (B,1,N,2) -> (B,N,N,2)
        
        # Step 3: 在每条边上采样K个点（包含端点，均匀采样）
        # t: (K,) 从0到1的采样参数
        t = torch.linspace(0, 1, self.K, device=device)  # (K,)
        
        # 插值: sample_points = src + t * (dst - src)
        # 维度广播: (B,N,N,2) + (K,1) * (B,N,N,2) -> (B,N,N,K,2)
        sample_points = src.unsqueeze(3) + t.view(1, 1, 1, self.K, 1) * (dst.unsqueeze(3) - src.unsqueeze(3))
        # sample_points: (B, N, N, K, 2)
        
        # Step 4: 从feature map采样顶点特征
        # grid_sample要求输入grid为(B, H_out, W_out, 2)
        # 我们需要把(B, N, N, K, 2) reshape为(B, N*N*K, 1, 2)
        sample_points_flat = sample_points.reshape(B, N * N * self.K, 1, 2)
        
        # 采样: (B, F, N*N*K, 1)
        sampled_feat = F.grid_sample(
            feat_map, 
            sample_points_flat,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        )  # (B, F, N*N*K, 1)
        
        # 恢复维度: (B, F, N, N, K)
        sampled_feat = sampled_feat.squeeze(-1).reshape(B, D, N, N, self.K)
        sampled_feat = sampled_feat.permute(0, 2, 3, 4, 1)  # (B, N, N, K, F)
        
        # Step 5: 聚合K个采样特征为边特征
        # Flatten K*F -> Linear -> F'
        edge_feat_flat = sampled_feat.reshape(B, N, N, self.K * D)  # (B, N, N, K*F)
        edge_feat = self.edge_mlp(edge_feat_flat)  # (B, N, N, edge_dim)
        # 转换为(B, edge_dim, N, N)以适应后续卷积操作
        edge_feat = edge_feat.permute(0, 3, 1, 2)  # (B, edge_dim, N, N)
        
        return edge_feat
    