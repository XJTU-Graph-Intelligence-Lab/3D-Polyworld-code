import math
import torch
import numpy as np
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple
from abc import ABCMeta, abstractmethod
from torch_scatter import scatter

from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing
np.set_printoptions(threshold=np.inf)
import scipy.spatial
import time
# from torch_cluster import radius_graph


def nearest_radius_search(x, y, r, batch_x=None, batch_y=None, max_num_neighbors=32):
    
    device = x.device
    x = x.cpu().detach() if x.is_cuda else x.detach()
    y = y.cpu().detach() if y.is_cuda else y.detach()

    if batch_x is None:
        batch_x = x.new_zeros(x.size(0), dtype=torch.long)
    if batch_y is None:
        batch_y = y.new_zeros(y.size(0), dtype=torch.long)
    if batch_x.is_cuda:
        batch_x = batch_x.cpu()
    if batch_y.is_cuda:
        batch_y = batch_y.cpu()
    

    x = x.view(-1, 1) if x.dim() == 1 else x
    y = y.view(-1, 1) if y.dim() == 1 else y

    assert x.dim() == 2 and batch_x.dim() == 1
    assert y.dim() == 2 and batch_y.dim() == 1
    assert x.size(1) == y.size(1)
    assert x.size(0) == batch_x.size(0)
    assert y.size(0) == batch_y.size(0)

    x_offset = torch.cat([x, 2 * r * batch_x.float().unsqueeze(-1)], dim=-1)
    y_offset = torch.cat([y, 2 * r * batch_y.float().unsqueeze(-1)], dim=-1)

    def get_edge_index(x_offset, y_offset, r, max_num_neighbors):
        tree = scipy.spatial.cKDTree(y_offset.numpy())
        distances, col = tree.query(x_offset.numpy(), k=max_num_neighbors, distance_upper_bound=r + 1e-8)
        col = [torch.from_numpy(c).to(torch.long) for c in col]
        row = [torch.full_like(c, i) for i, c in enumerate(col)]
        row, col = torch.cat(row, dim=0), torch.cat(col, dim=0)
        mask = col < int(tree.n)
        return row[mask], col[mask]
    x2y_row, x2y_col = get_edge_index(x_offset, y_offset, r, max_num_neighbors)
    y2x_col, y2x_row = get_edge_index(y_offset, x_offset, r, max_num_neighbors)
    # final_row = torch.cat([x2y_row, y2x_row], dim=0)
    # final_col = torch.cat([x2y_col, y2x_col], dim=0)

    final_row = x2y_row
    final_col = x2y_col
    # final_row = y2x_row
    # final_col = y2x_col

    edges = torch.stack([final_row, final_col], dim=0)
    # edges = torch.unique(edges, dim=1)  # 按列去重

    return edges.to(device)


def pad_graph_edges(row, col, edge_graph_id, most_e_counts):
    device = row.device
    edge_graph_id = edge_graph_id.to(device)

    # 找每个图的边数量（用 unique_consecutive 可省略排序）
    graph_ids, counts = torch.unique(edge_graph_id, return_counts=True)
    num_graphs = graph_ids.size(0)
    # print('graph_ids', graph_ids)
    row_padded = []
    col_padded = []
    padding_mask = []

    ptr = 0
    for i in range(num_graphs):
        count = counts[i].item()
        gid = graph_ids[i].item()
        row_g = row[ptr:ptr + count]
        col_g = col[ptr:ptr + count]

        need_pad = most_e_counts - count
        if need_pad > 0:
            # 用该图第一个边进行 padding
            pad_row = row_g[0].repeat(need_pad)
            pad_col = col_g[0].repeat(need_pad)

            row_g = torch.cat([row_g, pad_row])
            col_g = torch.cat([col_g, pad_col])
            mask = torch.cat([torch.ones(count, dtype=torch.bool, device=device),
                              torch.zeros(need_pad, dtype=torch.bool, device=device)])
        else:
            mask = torch.ones(count, dtype=torch.bool, device=device)

        row_padded.append(row_g)
        col_padded.append(col_g)
        padding_mask.append(mask)
        ptr += count

    # 拼接为 [num_graphs, most_e_counts]
    row_out = torch.stack(row_padded)
    # print(row_out.shape)
    row_out = row_out.reshape(1,-1).squeeze(0)
    col_out = torch.stack(col_padded)
    # print(col_out.shape)
    col_out = col_out.reshape(1,-1).squeeze(0)
    mask_out = torch.stack(padding_mask)
    # print(mask_out.shape)
    mask_out = mask_out.reshape(1,-1).squeeze(0)

    return row_out, col_out, mask_out
def radius_graph_with_padding(x,
                 r,
                 batch=None,
                 loop=False,
                 padding_mask=None,
                 max_num_neighbors=32,
                 flow='source_to_target'):
    assert flow in ['source_to_target', 'target_to_source']
    if batch is None:
        batch = x.new_zeros(x.size(0), dtype=torch.long)
    
    # 如果有padding_mask，应用它过滤数据
    if padding_mask is not None:
        original_indices = torch.arange(x.size(0), device=x.device)
        # # 确保mask是布尔类型
        # padding_mask = padding_mask.bool()
        
        # 过滤无效点
        valid_indices = original_indices[padding_mask]
        x_valid = x[padding_mask]
        batch_valid = batch[padding_mask]
        # print('batch',batch)
        # print('batch_valid',batch_valid)
        # 只在有效点上进行搜索
        row, col = nearest_radius_search(
            x_valid, x_valid, r, batch_valid, batch_valid, max_num_neighbors + 1
        )
        # print('row',row)
        # print('col',col)
        # 映射索引回原始空间
        
        row = valid_indices[row]
        col = valid_indices[col]
        
        edge_graph_id = batch[row]
        # print('before padding ', edge_graph_id)
        graph_id, e_counts = torch.unique(edge_graph_id, return_counts=True)

        # 找出最大计数的索引
        max_graph_id = torch.argmax(e_counts)

        # 最常出现的值 和 其出现次数
        most_graph_id = graph_id[max_graph_id].item()
        most_e_counts = e_counts[max_graph_id].item()
        row, col, padding_mask1 = pad_graph_edges(row, col, edge_graph_id, most_e_counts)
        # print('1')
    else: 
        row, col = nearest_radius_search(x, x, r, batch, batch, max_num_neighbors + 1)
        # print('2')
    # row, col = (col, row) if flow == 'source_to_target' else (row, col)
    if not loop:
        mask = row != col
        row, col = row[mask], col[mask]
    return torch.stack([row, col], dim=0),padding_mask1

def radius_graph(x,
                 r,
                 batch=None,
                 loop=False,
                 padding_mask=None,
                 max_num_neighbors=32,
                 flow='source_to_target'):
    r"""Computes graph edges to all points within a given distance.

    Args:
        x (Tensor): Node feature matrix
            :math:`\mathbf{X} \in \mathbb{R}^{N \times F}`.
        r (float): The radius.
        batch (LongTensor, optional): Batch vector
            :math:`\mathbf{b} \in {\{ 0, \ldots, B-1\}}^N`, which assigns each
            node to a specific example. (default: :obj:`None`)
        loop (bool, optional): If :obj:`True`, the graph will contain
            self-loops. (default: :obj:`False`)
        max_num_neighbors (int, optional): The maximum number of neighbors to
            return for each element in :obj:`y`. (default: :obj:`32`)
        flow (string, optional): The flow direction when using in combination
            with message passing (:obj:`"source_to_target"` or
            :obj:`"target_to_source"`). (default: :obj:`"source_to_target"`)

    :rtype: :class:`LongTensor`

    .. testsetup::

        import torch
        from torch_cluster import radius_graph

    .. testcode::

        >>> x = torch.Tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        >>> batch = torch.tensor([0, 0, 0, 0])
        >>> edge_index = radius_graph(x, r=1.5, batch=batch, loop=False)
    """

    assert flow in ['source_to_target', 'target_to_source']
    if batch is None:
        batch = x.new_zeros(x.size(0), dtype=torch.long)
    
    # 如果有padding_mask，应用它过滤数据
    if padding_mask is not None:
        original_indices = torch.arange(x.size(0), device=x.device)
        # # 确保mask是布尔类型
        # padding_mask = padding_mask.bool()
        
        # 过滤无效点
        valid_indices = original_indices[padding_mask]
        x_valid = x[padding_mask]
        batch_valid = batch[padding_mask]
        
        # 只在有效点上进行搜索
        row, col = nearest_radius_search(
            x_valid, x_valid, r, batch_valid, batch_valid, max_num_neighbors + 1
        )
        
        # 映射索引回原始空间
        row = valid_indices[row]
        col = valid_indices[col]
    else: 
        row, col = nearest_radius_search(x, x, r, batch, batch, max_num_neighbors + 1)
    row, col = (col, row) if flow == 'source_to_target' else (row, col)
    if not loop:
        mask = row != col
        row, col = row[mask], col[mask]
    return torch.stack([row, col], dim=0)
    # return row, col

class CosineCutoff(nn.Module):
    
    def __init__(self, cutoff):
        super(CosineCutoff, self).__init__()
        
        self.cutoff = cutoff

    def forward(self, distances):
        cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff) + 1.0)
        cutoffs = cutoffs * (distances < self.cutoff).float()
        return cutoffs


class ExpNormalSmearing(nn.Module):
    def __init__(self, cutoff=5.0, num_rbf=50, trainable=True):
        super(ExpNormalSmearing, self).__init__()
        self.cutoff = cutoff
        self.num_rbf = num_rbf
        self.trainable = trainable

        self.alpha = 5.0 / cutoff
        self.cutoff_fn = CosineCutoff(cutoff)
        means, betas = self._initial_params()
        if trainable:
            self.register_parameter("means", nn.Parameter(means))
            self.register_parameter("betas", nn.Parameter(betas))
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = torch.exp(torch.scalar_tensor(-self.cutoff))
        means = torch.linspace(start_value, 1, self.num_rbf)
        betas = torch.tensor([(2 / self.num_rbf * (1 - start_value)) ** -2] * self.num_rbf)
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist):
        dist = dist.unsqueeze(-1)
        return  torch.exp(-self.betas * (torch.exp(self.alpha * (-dist)) - self.means) ** 2)


class GaussianSmearing(nn.Module):
    def __init__(self, cutoff=5.0, num_rbf=50, trainable=True):
        super(GaussianSmearing, self).__init__()
        self.cutoff = cutoff
        self.num_rbf = num_rbf
        self.trainable = trainable

        offset, coeff = self._initial_params()
        if trainable:
            self.register_parameter("coeff", nn.Parameter(coeff))
            self.register_parameter("offset", nn.Parameter(offset))
        else:
            self.register_buffer("coeff", coeff)
            self.register_buffer("offset", offset)

    def _initial_params(self):
        offset = torch.linspace(0, self.cutoff, self.num_rbf)
        coeff = -0.5 / (offset[1] - offset[0]) ** 2
        return offset, coeff

    def reset_parameters(self):
        offset, coeff = self._initial_params()
        self.offset.data.copy_(offset)
        self.coeff.data.copy_(coeff)

    def forward(self, dist):
        dist = dist.unsqueeze(-1) - self.offset
        return torch.exp(self.coeff * torch.pow(dist, 2))


rbf_class_mapping = {"gauss": GaussianSmearing, "expnorm": ExpNormalSmearing}


class ShiftedSoftplus(nn.Module):
    def __init__(self):
        super(ShiftedSoftplus, self).__init__()
        self.shift = torch.log(torch.tensor(2.0)).item()

    def forward(self, x):
        return F.softplus(x) - self.shift


class Swish(nn.Module):
    def __init__(self):
        super(Swish, self).__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)


act_class_mapping = {"ssp": ShiftedSoftplus, "silu": nn.SiLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "swish": Swish}



class VecLayerNorm(nn.Module):
    def __init__(self, hidden_channels, trainable, norm_type="max_min"):
        super(VecLayerNorm, self).__init__()
        
        self.hidden_channels = hidden_channels
        self.eps = 1e-12
        
        weight = torch.ones(self.hidden_channels)
        if trainable:
            self.register_parameter("weight", nn.Parameter(weight))
        else:
            self.register_buffer("weight", weight)
        
        if norm_type == "rms":
            self.norm = self.rms_norm
        elif norm_type == "max_min":
            self.norm = self.max_min_norm
        else:
            self.norm = self.none_norm
        
        self.reset_parameters()

    def reset_parameters(self):
        weight = torch.ones(self.hidden_channels)
        self.weight.data.copy_(weight)
    
    def none_norm(self, vec):
        return vec
        
    def rms_norm(self, vec):
        # vec: (num_atoms, 2, hidden_channels)
        dist = torch.norm(vec, dim=1)
        
        if (dist == 0).all():
            return torch.zeros_like(vec)
        
        dist = dist.clamp(min=self.eps)
        dist = torch.sqrt(torch.mean(dist ** 2, dim=-1)) #对个数求平均
        # print('dist ', torch.any(dist==0))
        return vec / F.relu(dist).unsqueeze(-1).unsqueeze(-1)
    
    def max_min_norm(self, vec):
        # vec: (num_atoms, 2, hidden_channels)
        dist = torch.norm(vec, dim=1, keepdim=True)
        
        if (dist == 0).all():
            return torch.zeros_like(vec)
        
        dist = dist.clamp(min=self.eps)
        direct = vec / dist
        
        max_val, _ = torch.max(dist, dim=-1)
        min_val, _ = torch.min(dist, dim=-1)
        delta = (max_val - min_val).view(-1)
        delta = torch.where(delta == 0, torch.ones_like(delta), delta)
        dist = (dist - min_val.view(-1, 1, 1)) / delta.view(-1, 1, 1)
        
        return F.relu(dist) * direct

    def forward(self, vec):
        # vec: (num_atoms, 2, hidden_channels)
        if vec.shape[1] == 3:
            vec = self.norm(vec)
            return vec * self.weight.unsqueeze(0).unsqueeze(0)
        elif vec.shape[1] == 2:
            vec = self.norm(vec)
            return vec * self.weight.unsqueeze(0).unsqueeze(0)
        elif vec.shape[1] == 8:
            vec1, vec2 = torch.split(vec, [3, 5], dim=1)
            vec1 = self.norm(vec1)
            vec2 = self.norm(vec2)
            vec = torch.cat([vec1, vec2], dim=1)
            return vec * self.weight.unsqueeze(0).unsqueeze(0)
        else:
            raise ValueError("VecLayerNorm only support 3 or 8 channels")


class Distance(nn.Module):
    def __init__(self, cutoff, max_num_neighbors=32, loop=True):
        super(Distance, self).__init__()
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors
        self.loop = loop

    def forward(self, pos, batch,paddings):
        ##更改
        edge_index1,padding_mask1 = radius_graph_with_padding(pos, r=self.cutoff, batch=batch, loop=self.loop,padding_mask=paddings, max_num_neighbors=self.max_num_neighbors)
        edge_index = edge_index1[padding_mask1.unsqueeze(0).expand(2, -1)]
        edge_index = edge_index.reshape(2,-1)  # 只保留有效的边
        # edge_index = radius_graph(pos, r=self.cutoff, batch=batch, loop=self.loop,padding_mask=paddings, max_num_neighbors=self.max_num_neighbors)
        edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
        if self.loop:
            mask = edge_index[0] != edge_index[1]
            edge_weight = torch.zeros(edge_vec.size(0), device=edge_vec.device)
            edge_weight[mask] = torch.norm(edge_vec[mask], dim=-1)
        else:
            edge_weight = torch.norm(edge_vec, dim=-1)

        # return edge_index, edge_weight, edge_vec
        return edge_index1, edge_index, edge_weight, edge_vec, padding_mask1



class NeighborEmbedding(MessagePassing):
    def __init__(self, hidden_channels, num_rbf):
        super(NeighborEmbedding, self).__init__(aggr="add")
        # self.embedding = nn.Embedding(max_z, hidden_channels)
        self.distance_proj = nn.Linear(num_rbf, hidden_channels)
        self.combine = nn.Linear(hidden_channels * 2, hidden_channels)
        # self.dropout = nn.Dropout(p=0.2)
        
        self.reset_parameters()
        
    def reset_parameters(self):
        # self.embedding.reset_parameters()
        nn.init.xavier_uniform_(self.distance_proj.weight)
        nn.init.xavier_uniform_(self.combine.weight)
        self.distance_proj.bias.data.fill_(0)
        self.combine.bias.data.fill_(0)

    def forward(self, x, edge_index, edge_attr):

        mask = edge_index[0] != edge_index[1]
        if not mask.all():
            edge_index = edge_index[:, mask]
            edge_attr = edge_attr[mask]
        # W = self.dropout(self.distance_proj(edge_attr))
        W = self.distance_proj(edge_attr)
        x_neighbors = x
        x_neighbors = self.propagate(edge_index, x=x_neighbors, W=W, size=None)
        # x_neighbors = self.dropout(self.combine(torch.cat([x, x_neighbors], dim=1)))
        x_neighbors = self.combine(torch.cat([x, x_neighbors], dim=1))
        return x_neighbors

    def message(self, x_j, W):

        return x_j * W
    
class EdgeEmbedding(nn.Module):
    def __init__(self, num_rbf, hidden_channels):
        super(EdgeEmbedding, self).__init__()
        self.edge_proj = nn.Linear(num_rbf, hidden_channels)
        ##
        # self.dropout = nn.Dropout(p=0.2)
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.edge_proj.weight)
        self.edge_proj.bias.data.fill_(0)
        
    def forward(self, edge_dist_attr,edge_visual_attr):
        # 边的特征由
        # 两个端点的特征之和
        # 改为在边上进行采样，所有特征拼接经过Linear层
        # return  edge_visual_attr * self.dropout(self.edge_proj(edge_dist_attr))
        return  edge_visual_attr * self.edge_proj(edge_dist_attr)
    


class GeometryAwareGraphTransformerBlock(nn.Module):

    def __init__(
        self,
        vecnorm_type='rms',  ##### 参数敏感，不能设置为None,不然在计算分数时会出现无效值
        trainable_vecnorm=False,
        num_heads=4,
        num_layers=4,
        hidden_channels=64,
        num_rbf=6,
        rbf_type="expnorm",
        trainable_rbf=False,
        activation="silu",
        attn_activation="silu",
        cutoff=3,
        max_num_neighbors=50,
        vertex_type="None",
        add_loop=True,
        num_edge_samples = 16,
        dropout = 0.5
    ):
        super(GeometryAwareGraphTransformerBlock, self).__init__()
        # self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.vecnorm_type = vecnorm_type
        self.trainable_vecnorm = trainable_vecnorm
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.num_rbf = num_rbf
        self.rbf_type = rbf_type
        self.trainable_rbf = trainable_rbf
        self.activation = activation
        self.attn_activation = attn_activation
        self.num_edge_samples = num_edge_samples
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors

        self.distance_expansion = rbf_class_mapping[rbf_type](cutoff, num_rbf, trainable_rbf)
        self.neighbor_embedding = NeighborEmbedding(hidden_channels, num_rbf) # 增加neighbor_embedding,去除其中cutoff
        self.edge_embedding = EdgeEmbedding(num_rbf, hidden_channels)

        self.vis_mp_layers = nn.ModuleList()
        vis_mp_kwargs = dict(
            num_heads=num_heads, 
            hidden_channels=hidden_channels, 
            activation=activation, 
            attn_activation=attn_activation, 
            cutoff=cutoff, 
            vecnorm_type=vecnorm_type, 
            trainable_vecnorm=trainable_vecnorm,
            dropout = dropout,
        )
        vis_mp_class = GEOMETRY_MESSAGE_PASSING_MAP.get(vertex_type, GeometryAwareMessagePassing)
        for _ in range(num_layers - 1):
            layer = vis_mp_class(last_layer=False, **vis_mp_kwargs)
            self.vis_mp_layers.append(layer)
        self.vis_mp_layers.append(vis_mp_class(last_layer=True, **vis_mp_kwargs))
        self.out_norm = nn.LayerNorm(hidden_channels)
        self.vec_out_norm = VecLayerNorm(hidden_channels, trainable=trainable_vecnorm, norm_type=vecnorm_type)
        self.reset_parameters()

    def reset_parameters(self):
        self.distance_expansion.reset_parameters()
        self.neighbor_embedding.reset_parameters()
        self.edge_embedding.reset_parameters()
        for layer in self.vis_mp_layers:
            layer.reset_parameters()
        self.out_norm.reset_parameters()
        self.vec_out_norm.reset_parameters()
    
    def forward(self,feat,vec,edge_index,edge_weight,edge_vec,edge_visual_attr) -> Tuple[Tensor, Tensor]:  
        edge_dist_attr = self.distance_expansion(edge_weight)
        edge_attr = self.edge_embedding(edge_dist_attr,edge_visual_attr) # [E,F]
        feat = self.neighbor_embedding(feat, edge_index, edge_dist_attr) 
        # ViS-MP Layers # vis_mp_layers 
        for attn in self.vis_mp_layers:
            dx, dvec = attn(feat, vec, edge_index, edge_weight, edge_attr, edge_vec)
            feat = feat + dx
            vec = vec + dvec

        feat = self.out_norm(feat) 
        vec = self.vec_out_norm(vec) 
        return feat, vec


class GeometryAwareMessagePassing(MessagePassing):
    def __init__(
        self,
        num_heads,
        hidden_channels,
        activation,
        attn_activation,
        cutoff,
        vecnorm_type,
        trainable_vecnorm,
        last_layer=False,
        dropout = 0.5,
    ):
        super(GeometryAwareMessagePassing, self).__init__(aggr="add", node_dim=0)
        assert hidden_channels % num_heads == 0, (
            f"The number of hidden channels ({hidden_channels}) "
            f"must be evenly divisible by the number of "
            f"attention heads ({num_heads})"
        )

        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.head_dim = hidden_channels // num_heads

        # self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        ###################################################
        self.layernorm = nn.LayerNorm(hidden_channels)
        # self.layernorm = nn.BatchNorm1d(hidden_channels)
        ###################################################

        self.vec_layernorm = VecLayerNorm(hidden_channels, trainable=trainable_vecnorm, norm_type=vecnorm_type)
        
        self.act = act_class_mapping[activation]()
        self.attn_activation = act_class_mapping[attn_activation]()

        self.vec_proj = nn.Linear(hidden_channels, hidden_channels * 3, bias=False)
        
        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels)
        self.dk_proj = nn.Linear(hidden_channels, hidden_channels)
        self.dv_proj = nn.Linear(hidden_channels, hidden_channels)
        
        self.s_proj = nn.Linear(hidden_channels, hidden_channels * 2)
        self.o_proj = nn.Linear(hidden_channels, hidden_channels * 3)

        self.reset_parameters()
    @staticmethod
    def vector_rejection(vec, d_ij):
        vec_proj = (vec * d_ij.unsqueeze(2)).sum(dim=1, keepdim=True)
        return vec - vec_proj * d_ij.unsqueeze(2)

    def reset_parameters(self):
        self.layernorm.reset_parameters()
        self.vec_layernorm.reset_parameters()
        nn.init.xavier_uniform_(self.q_proj.weight)
        self.q_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.k_proj.weight)
        self.k_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.v_proj.weight)
        self.v_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.o_proj.weight)
        self.o_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.s_proj.weight)
        self.s_proj.bias.data.fill_(0)

        nn.init.xavier_uniform_(self.vec_proj.weight)
        nn.init.xavier_uniform_(self.dk_proj.weight)
        self.dk_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.dv_proj.weight)
        self.dv_proj.bias.data.fill_(0)

        
    def forward(self, x, vec, edge_index, r_ij, f_ij, d_ij):
        x = self.layernorm(x)
        vec = self.vec_layernorm(vec)
        # q = self.dropout(self.q_proj(x).reshape(-1, self.num_heads, self.head_dim))
        # k = self.dropout(self.k_proj(x).reshape(-1, self.num_heads, self.head_dim))
        # v = self.dropout(self.v_proj(x).reshape(-1, self.num_heads, self.head_dim))
        # dk = self.dropout(self.act(self.dk_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim))
        # dv = self.dropout(self.act(self.dv_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim))
 
        q = self.q_proj(x).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(-1, self.num_heads, self.head_dim)
        dk = self.act(self.dk_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        dv = self.act(self.dv_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
              
        vec1, vec2, vec3 = torch.split(self.vec_proj(vec), self.hidden_channels, dim=-1)
        vec_dot = (vec1 * vec2).sum(dim=1)
        # propagate_type: (q: Tensor, k: Tensor, v: Tensor, dk: Tensor, dv: Tensor, vec: Tensor, r_ij: Tensor, d_ij: Tensor)
        x, vec_out = self.propagate(
            edge_index,
            q=q,
            k=k,
            v=v,
            dk=dk,
            dv=dv,
            vec=vec,
            r_ij=r_ij,
            d_ij=d_ij,
            size=None,
        )
        o1, o2, o3 = torch.split(self.o_proj(x), self.hidden_channels, dim=1)
        dx = vec_dot * o2 + o3
        dvec = vec3 * o1.unsqueeze(1) + vec_out
        return dx, dvec

    def message(self, q_i, k_j, v_j, vec_j, dk, dv, r_ij, d_ij):

        attn = (q_i * k_j * dk).sum(dim=-1)
        # attn = self.dropout(self.attn_activation(attn)) * r_ij.unsqueeze(1) # alpha * r_ij
        attn = self.attn_activation(attn) * r_ij.unsqueeze(1) # alpha * r_ij
        
        v_j = v_j * dv # (24)右边
        v_j = (v_j * attn.unsqueeze(2)).view(-1, self.hidden_channels) # m_ij

        # s1, s2 = torch.split(self.dropout(self.act(self.s_proj(v_j))), self.hidden_channels, dim=1)
        s1, s2 = torch.split(self.act(self.s_proj(v_j)), self.hidden_channels, dim=1)
        vec_j = vec_j * s1.unsqueeze(1) + s2.unsqueeze(1) * d_ij.unsqueeze(2)
        # print('out',torch.any(torch.isnan(vec_j)),torch.any(torch.isnan(s1)), torch.any(torch.isnan(s2)),torch.any(torch.isnan(d_ij)))
    
        return v_j, vec_j
    

    def aggregate(
        self,
        features: Tuple[torch.Tensor, torch.Tensor],
        index: torch.Tensor,
        ptr: Optional[torch.Tensor],
        dim_size: Optional[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, vec = features
        x = scatter(x, index, dim=self.node_dim, dim_size=dim_size)
        vec = scatter(vec, index, dim=self.node_dim, dim_size=dim_size)
        return x, vec

    def update(self, inputs: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return inputs



class GatedEquivariantBlock(nn.Module):
    """
    Gated Equivariant Block as defined in Schütt et al. (2021):
    Equivariant message passing for the prediction of tensorial properties and molecular spectra
    """
    def __init__(
        self,
        hidden_channels,
        out_channels,
        intermediate_channels=None,
        activation="silu",
        scalar_activation=False,
    ):
        super(GatedEquivariantBlock, self).__init__()
        self.out_channels = out_channels

        if intermediate_channels is None:
            intermediate_channels = hidden_channels

        self.vec1_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.vec2_proj = nn.Linear(hidden_channels, out_channels, bias=False)
        # self.dropout = nn.Dropout(p=0.2) 
        act_class = act_class_mapping[activation]
        self.update_net = nn.Sequential(
            nn.Linear(hidden_channels * 2, intermediate_channels),
            act_class(),
            nn.Linear(intermediate_channels, out_channels * 2),
        )

        self.act = act_class() if scalar_activation else None
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.vec1_proj.weight)
        nn.init.xavier_uniform_(self.vec2_proj.weight)
        nn.init.xavier_uniform_(self.update_net[0].weight)
        self.update_net[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.update_net[2].weight)
        self.update_net[2].bias.data.fill_(0)
    
    def forward(self, x, v):
        # vec1 = torch.norm(self.dropout(self.vec1_proj(v)), dim=-2)
        # vec2 = self.dropout(self.vec2_proj(v))
        vec1 = torch.norm(self.vec1_proj(v), dim=-2)
        vec2 = self.vec2_proj(v)

        x = torch.cat([x, vec1], dim=-1)
        x, v = torch.split(self.update_net(x), self.out_channels, dim=-1)
        v = v.unsqueeze(1) * vec2

        if self.act is not None:
            x = self.act(x)
        return x, v



class EquivariantScalar(nn.Module):
    def __init__(self, hidden_channels, activation="silu"):
        super(EquivariantScalar, self).__init__()
        self.output_network = nn.ModuleList([
                GatedEquivariantBlock(
                    hidden_channels,
                    hidden_channels,
                    activation=activation,
                    scalar_activation=True,
                ),
                GatedEquivariantBlock(
                    hidden_channels, 
                    hidden_channels, 
                    activation=activation,
                    scalar_activation=False,
                ),
        ])
        
        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.output_network:
            layer.reset_parameters()
    
    def forward(self, x, v):
        for layer in self.output_network:
            x, v = layer(x, v)
        # include v in output to make sure all parameters have a gradient
        # return x ,v 
        return x + v.sum()*0  , v
class EdgeAwareGeometryMessagePassing(GeometryAwareMessagePassing):
    
    def __init__(
        self, 
        num_heads, 
        hidden_channels, 
        activation, 
        attn_activation, 
        cutoff, 
        vecnorm_type, 
        trainable_vecnorm, 
        last_layer=False
    ):
        super().__init__(num_heads, hidden_channels, activation, attn_activation, cutoff, vecnorm_type, trainable_vecnorm, last_layer)

    def forward(self, x, vec, edge_index, r_ij, f_ij, d_ij):
        x = self.layernorm(x)
        vec = self.vec_layernorm(vec)
        
        q = self.q_proj(x).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(-1, self.num_heads, self.head_dim)
        dk = self.act(self.dk_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        dv = self.act(self.dv_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        
        vec1, vec2, vec3 = torch.split(self.vec_proj(vec), self.hidden_channels, dim=-1)
        vec_dot = (vec1 * vec2).sum(dim=1)
        
        # propagate_type: (q: Tensor, k: Tensor, v: Tensor, dk: Tensor, dv: Tensor, vec: Tensor, r_ij: Tensor, d_ij: Tensor)
        x, vec_out = self.propagate(
            edge_index,
            q=q,
            k=k,
            v=v,
            dk=dk,
            dv=dv,
            vec=vec,
            r_ij=r_ij,
            d_ij=d_ij,
            size=None,
        )
        
        o1, o2, o3 = torch.split(self.o_proj(x), self.hidden_channels, dim=1)
        dx = vec_dot * o2 + o3
        dvec = vec3 * o1.unsqueeze(1) + vec_out
        return dx, dvec
    
class NodeAwareGeometryMessagePassing(GeometryAwareMessagePassing):
    def __init__(
        self,
        num_heads,
        hidden_channels,
        activation,
        attn_activation,
        cutoff,
        vecnorm_type,
        trainable_vecnorm,
        last_layer=False,
    ):
        super().__init__(num_heads, hidden_channels, activation, attn_activation, cutoff, vecnorm_type, trainable_vecnorm, last_layer)
        
        self.o_proj = nn.Linear(hidden_channels, hidden_channels * 4)
        
    def forward(self, x, vec, edge_index, r_ij, f_ij, d_ij):
        x = self.layernorm(x)
        vec = self.vec_layernorm(vec)
        
        q = self.q_proj(x).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(-1, self.num_heads, self.head_dim)
        dk = self.act(self.dk_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        dv = self.act(self.dv_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        
        vec1, vec2, vec3 = torch.split(self.vec_proj(vec), self.hidden_channels, dim=-1)
        vec_dot = (vec1 * vec2).sum(dim=1)
        
        # propagate_type: (q: Tensor, k: Tensor, v: Tensor, dk: Tensor, dv: Tensor, vec: Tensor, r_ij: Tensor, d_ij: Tensor)
        x, vec_out, t_dot = self.propagate(
            edge_index,
            q=q,
            k=k,
            v=v,
            dk=dk,
            dv=dv,
            vec=vec,
            r_ij=r_ij,
            d_ij=d_ij,
            size=None,
        )
        
        o1, o2, o3, o4 = torch.split(self.o_proj(x), self.hidden_channels, dim=1)
        dx = vec_dot * o2 + t_dot * o3 + o4
        dvec = vec3 * o1.unsqueeze(1) + vec_out
        
        return dx, dvec

    def message(self, q_i, k_j, v_j, vec_i, vec_j, dk, dv, r_ij, d_ij):

        attn = (q_i * k_j * dk).sum(dim=-1)
        attn = self.attn_activation(attn)* r_ij.unsqueeze(1)
        
        v_j = v_j * dv
        v_j = (v_j * attn.unsqueeze(2)).view(-1, self.hidden_channels)
        
        t1 = self.vector_rejection(self.t_trg_proj(vec_i), d_ij)
        t2 = self.vector_rejection(self.t_src_proj(vec_i), -d_ij)
        t_dot = (t1 * t2).sum(dim=1)

        s1, s2 = torch.split(self.act(self.s_proj(v_j)), self.hidden_channels, dim=1)
        vec_j = vec_j * s1.unsqueeze(1) + s2.unsqueeze(1) * d_ij.unsqueeze(2)
    
        return v_j, vec_j, t_dot

    def aggregate(
        self,
        features: Tuple[torch.Tensor, torch.Tensor],
        index: torch.Tensor,
        ptr: Optional[torch.Tensor],
        dim_size: Optional[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, vec, t_dot = features
        x = scatter(x, index, dim=self.node_dim, dim_size=dim_size)
        vec = scatter(vec, index, dim=self.node_dim, dim_size=dim_size)
        t_dot = scatter(t_dot, index, dim=self.node_dim, dim_size=dim_size)
        return x, vec, t_dot
    
GEOMETRY_MESSAGE_PASSING_MAP = {'Node': NodeAwareGeometryMessagePassing, 'Edge': EdgeAwareGeometryMessagePassing, 'None': GeometryAwareMessagePassing}

class ScaleLayer(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
        
    def forward(self, x):
        return x * self.scale
    
class RoofConditionedSideGraphTransformer(nn.Module):
    def __init__(
        self,
        config
    ):
        super(RoofConditionedSideGraphTransformer, self).__init__()
        self.config = config
        self.num_edge_samples = config.num_edge_samples
        self.hidden_channels = config.hidden_channels
        self.roof_block = GeometryAwareGraphTransformerBlock(**config.roof_block)
        self.foot_block = GeometryAwareGraphTransformerBlock(**config.foot_block)
        self.cross_layer_block = GeometryAwareGraphTransformerBlock(**config.cross_layer_block)
        self.output_model = EquivariantScalar(**config.output_params)
        self.sample_edge_linear = nn.Linear(self.num_edge_samples * self.hidden_channels, self.hidden_channels)
        self.reset_parameters()

        self.mlp_scale = nn.Sequential(
            nn.Linear(self.hidden_channels, self.hidden_channels),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels),
        )

    def reset_parameters(self):
        self.roof_block.reset_parameters()
        self.foot_block.reset_parameters()
        self.cross_layer_block.reset_parameters()
        self.output_model.reset_parameters()
    def get_edge_from_perm(self,perm):
        """
        将 B x N x N 的邻接矩阵转换为 PyTorch Geometric 的数据格式。
        :param adj_matrix: 形状为 B x N x N 的邻接矩阵。
        :return: PyTorch Geometric 的 Data 对象。
        """
        perm = perm.clone()
        B, N, _ = perm.shape
        # 获取对角线元素的索引
        diag_indices = torch.arange(N)

        # 批量操作，将所有对角线元素设为 0
        perm[:, diag_indices, diag_indices] = 0
        nonzero_indices = torch.nonzero(perm)

        # 创建边索引
        batch_indices = nonzero_indices[:, 0] * N
        row_indices = nonzero_indices[:, 1]
        col_indices = nonzero_indices[:, 2]
        row = row_indices + batch_indices
        col = col_indices + batch_indices
        edge_index = torch.stack([row, col], dim=0)
        # print('edge ', edge_index)
        # # 添加反向边
        reverse_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
        # 合并正向边和反向边
        edge_index = torch.cat([edge_index, reverse_edge_index], dim=1)

        # 添加自环
        self_loops = torch.arange(B * N).repeat(2, 1).to(perm.device)
        edge_index = torch.cat([edge_index, self_loops], dim=1)
        # print('final edge : ', edge_index)

        return edge_index
    def get_edge_graph_id(self,batch, edge_index):
        src, dst = edge_index
        edge_graph_id = batch[src]  # 默认采用src的graph id
        
        # 检测跨图的边 (src和dst不属于同一图的边)
        valid_edge_mask = (batch[src] == batch[dst])
        if not torch.all(valid_edge_mask):
            print('exist cross-graph edges')
            print(valid_edge_mask)

        return edge_graph_id
    def sample_edge_attr(self, edge_index, graph,batch,feature_map,padding_mask):
        edge_graph_id = self.get_edge_graph_id(batch, edge_index)
        source_points = graph[edge_index[0]].unsqueeze(1) # E,1,2
        target_points = graph[edge_index[1]].unsqueeze(1)

        sample_points = (torch.linspace(0, 1, self.num_edge_samples,device=source_points.device).unsqueeze(1).unsqueeze(0).repeat(edge_graph_id.size(0),1,2)*(target_points - source_points) + source_points)     
        B,D,H,W = feature_map.shape
        sample_points = (sample_points+1)/2*(H-1)      

 
        sample_points = sample_points.reshape(B,edge_graph_id.size(0)//B, self.num_edge_samples, 2)  # [E,sample,2]
        _,E,S,_ = sample_points.shape  # E/B, B, sample, 2
        sample_points_flat = sample_points.view(B,-1,2)  # [E/B,B,sample,2]
        x = torch.clamp(sample_points_flat[...,0], min=0, max=W-1).long()  # [E/B,B,sample]
        y = torch.clamp(sample_points_flat[...,1], min=0, max=H-1).long()  # [E/B,B,sample]
        batch_idx = torch.arange(B, device=feature_map.device).view(B, 1).repeat(1, E * S)  # [B, E*S]
        edge_feature = feature_map.permute(0,2,3,1)[batch_idx,  y, x]  # [B, E*S, F]
        edge_feature = edge_feature.reshape(B, E, S, D)  # [B, E/B, sample, F]
        edge_feature = edge_feature.reshape(B*E, S, D)
        edge_feature = edge_feature[padding_mask]
        edge_feature = edge_feature.reshape(-1, S*D)  # [E,sample*F]
        edge_feature = self.sample_edge_linear(edge_feature)
        return edge_feature
    def get_edge_feature(self, batch, feature_map, edge_index,graph):
        row = edge_index[0,:]
        col = edge_index[1,:]

        edge_graph_id = batch[row]
        # print('edge_graph_id',edge_graph_id)
        most_e_counts = torch.max(torch.bincount(edge_graph_id)).item()
        # print('most_e_counts',most_e_counts)
        row_pad,col_pad,pad_mask = pad_graph_edges(row,col,edge_graph_id,most_e_counts)
        edge_pad = torch.stack([row_pad,col_pad],dim=0)
        edge_feature = self.sample_edge_attr(edge_pad,graph,batch,feature_map,pad_mask)
        return edge_feature
    def get_edge_weight_vec(self,edge_index,graph):
        edge_vec = graph[edge_index[0]] - graph[edge_index[1]]
        mask = edge_index[0] != edge_index[1]
        edge_weight = torch.zeros(edge_vec.size(0), device=edge_vec.device)
        edge_weight[mask] = torch.norm(edge_vec[mask], dim=-1)
        edge_vec[mask] = edge_vec[mask] / (torch.norm(edge_vec[mask], dim=1).unsqueeze(1)+1e-8)
        return  edge_weight,edge_vec

    def forward(self, roof_features, foot_features, roof_graph, foot_graph,roof_matrix,roof_feature_map,foot_feature_map): 
        B,N,_= roof_graph.shape
        F = roof_features.shape[1]
        roof_graph = roof_graph.reshape(-1, 2).to(torch.float32)
        foot_graph = foot_graph.reshape(-1, 2).to(torch.float32)
        roof_features = roof_features.permute(0, 2, 1).contiguous().reshape(-1, F)
        foot_features = foot_features.permute(0, 2, 1).contiguous().reshape(-1, F)

        # roof_features = torch.concatenate([roof_features,roof_graph],dim=-1)
        # foot_features = torch.concatenate([foot_features,foot_graph],dim=-1)
        roof_features = self.mlp_scale(roof_features)
        foot_features = self.mlp_scale(foot_features)

        roof_vec =  torch.zeros(roof_features.size(0), 2, roof_features.size(1), device=roof_features.device) 
        foot_vec =  torch.zeros(foot_features.size(0), 2, foot_features.size(1), device=foot_features.device) 

        ### roof_aggr
        perm = roof_matrix.to(roof_features.device)
        roof_edge_index = self.get_edge_from_perm(perm) # 有自环
        roof_batch = torch.arange(B).repeat_interleave(N).to(torch.long).to(roof_graph.device)
        roof_edge_visual_feat = self.get_edge_feature(roof_batch,roof_feature_map,roof_edge_index,roof_graph)
        roof_edge_weight,roof_edge_vec = self.get_edge_weight_vec(roof_edge_index,roof_graph)
        roof_feat_sca,roof_feat_vec = self.roof_block(roof_features,roof_vec,roof_edge_index,roof_edge_weight,roof_edge_vec,roof_edge_visual_feat)
        # roof_feat_sca,roof_feat_vec = roof_features,roof_vec

        ### foot_aggr
        foot_batch = torch.arange(B).repeat_interleave(N).to(torch.long).to(foot_graph.device)
        foot_edge_index = radius_graph(foot_graph,r=3,batch=foot_batch,loop=True,max_num_neighbors=self.config.foot_block.max_num_neighbors+1)
        foot_edge_visual_feat = self.get_edge_feature(foot_batch,foot_feature_map,foot_edge_index,foot_graph)
        foot_edge_weight,foot_edge_vec = self.get_edge_weight_vec(foot_edge_index,foot_graph)
        foot_feat_sca,foot_feat_vec = self.foot_block(foot_features,foot_vec,foot_edge_index,foot_edge_weight,foot_edge_vec,foot_edge_visual_feat)
        # foot_feat_sca,foot_feat_vec = foot_features,foot_vec


        ### roof_foot_aggr
        all_feat = torch.cat([roof_feat_sca,foot_feat_sca],dim=0)
        all_vec = torch.cat([roof_feat_vec,foot_feat_vec],dim=0)
        all_graph = torch.cat([roof_graph,foot_graph],dim=0)  ## B*N+ B*N,2
        rf_batch = torch.cat([roof_batch,foot_batch],dim=0)
        edge_index = nearest_radius_search(roof_graph, foot_graph, r=3, batch_x=roof_batch, batch_y=foot_batch, max_num_neighbors=self.config.cross_layer_block.max_num_neighbors+1)
        row,col = edge_index[0,:], edge_index[1,:]
        col = col + B*N
        row, col = torch.cat([row, col], dim=0), torch.cat([col, row], dim=0)
        cross_layer_edge_index = torch.stack([col, row], dim=0)#### 只有顶底连边
        rf_loops = torch.arange(2* B * N).repeat(2, 1).to(perm.device)
        cross_layer_edge_index = torch.cat([cross_layer_edge_index, rf_loops], dim=1)
        # print(cross_layer_edge_index.shape)
        edge_feature_map = roof_feature_map + foot_feature_map
        cross_layer_visual_feat = self.get_edge_feature(rf_batch,edge_feature_map,cross_layer_edge_index,all_graph)

        #### 加上顶部顶点连边
        cross_layer_edge_index = torch.cat([cross_layer_edge_index,roof_edge_index],dim=1)
        cross_layer_visual_feat = torch.cat([cross_layer_visual_feat,roof_edge_visual_feat],dim=0)
        cross_layer_edge_weight,cross_layer_edge_vec = self.get_edge_weight_vec(cross_layer_edge_index,all_graph)
        
        # 去除自环的边和边特征
        # mask = cross_layer_edge_index[0] != cross_layer_edge_index[1]
        # cross_layer_edge_index = cross_layer_edge_index[:, mask]
        # cross_layer_edge_weight = cross_layer_edge_weight[mask]
        # cross_layer_edge_vec = cross_layer_edge_vec[mask]
        # cross_layer_visual_feat = cross_layer_visual_feat[mask]

        cross_layer_feat_sca,cross_layer_feat_vec = self.cross_layer_block(all_feat,all_vec,cross_layer_edge_index,cross_layer_edge_weight,cross_layer_edge_vec,cross_layer_visual_feat)
        ### output
        cross_layer_feat_sca,cross_layer_feat_vec = self.output_model(cross_layer_feat_sca,cross_layer_feat_vec)

        # cross_layer_feat_sca,cross_layer_feat_vec  = all_feat, all_vec
        roof_feat = cross_layer_feat_sca[:B*N,:]
        foot_feat = cross_layer_feat_sca[B*N:,:]

        roof_feat = roof_feat.reshape(B, N, F).permute(0, 2, 1).contiguous()
        foot_feat = foot_feat.reshape(B, N, F).permute(0, 2, 1).contiguous()

        return roof_feat, foot_feat
