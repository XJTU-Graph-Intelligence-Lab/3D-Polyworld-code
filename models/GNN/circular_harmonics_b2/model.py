"""B2: independent frequency-1/2 states, scalar contractions and gated readout.

States have shape [N, M, 2, C]; edge harmonics have shape [E, M, 2].
Only graph construction, radial features and image sampling reuse the baseline.
"""

import torch
from torch import nn
from torch_geometric.nn import MessagePassing
from torch_scatter import scatter

from ..geometry_aware_graph_transformer import (
    GeometryAwareGraphTransformerBlock as _BaselineBlock,
    GeometryAwareGraphTransformer as _BaselineTransformer,
    Distance, NeighborEmbedding, EdgeEmbedding,
    rbf_class_mapping, act_class_mapping,
)


class CircularHarmonics(nn.Module):
    """Normalize 2D displacements and encode nonzero directions without atan2."""

    def __init__(self, mmax=2, eps_dir=1e-8):
        super().__init__()
        if mmax not in (1, 2):
            raise ValueError("B2 supports mmax=1 or mmax=2")
        if eps_dir <= 0:
            raise ValueError("eps_dir must be positive")
        self.mmax = mmax
        self.eps_dir = eps_dir
        self.register_buffer(
            "reverse_sign", torch.tensor([(-1.0) ** m for m in range(1, mmax + 1)]),
            persistent=False,
        )

    def forward(self, displacement):
        if displacement.shape[-1] != 2:
            raise ValueError("CircularHarmonics expects 2D displacements")
        # Accumulate norms in float32 for low-precision inputs; retain float64.
        work = displacement.float() if displacement.dtype in (
            torch.float16, torch.bfloat16
        ) else displacement
        distance = torch.linalg.vector_norm(work, dim=-1, keepdim=True)
        unit = work / distance.clamp_min(self.eps_dir)
        unit = torch.where(distance > self.eps_dir, unit, torch.zeros_like(unit))
        harmonics = [unit]
        if self.mmax == 2:
            ux, uy = unit.unbind(-1)
            harmonics.append(torch.stack((ux.square() - uy.square(), 2 * ux * uy), -1))
        return torch.stack(harmonics, dim=-2).to(displacement.dtype)

    def reverse(self, harmonics):
        """H_m(-u) = (-1)^m H_m(u), including zero directions."""
        return harmonics * self.reverse_sign.to(harmonics).unsqueeze(-1)


class FrequencyLinear(nn.Module):
    """Independent channel maps for each frequency, shared over its 2 components."""

    def __init__(self, in_channels, out_channels, mmax):
        super().__init__()
        self.maps = nn.ModuleList([
            nn.Linear(in_channels, out_channels, bias=False) for _ in range(mmax)
        ])

    def reset_parameters(self):
        for layer in self.maps:
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, value):
        return torch.stack([layer(value[:, m]) for m, layer in enumerate(self.maps)], 1)


class CircularLayerNorm(nn.Module):
    """Normalize each frequency independently using invariant directional norms."""

    def __init__(self, hidden_channels, trainable=False, norm_type="rms", mmax=2):
        super().__init__()
        if norm_type not in ("rms", "max_min", "none", "None", None):
            raise ValueError(f"Unsupported circular norm: {norm_type}")
        self.mmax = mmax
        self.norm_type = norm_type
        weight = torch.ones(mmax, hidden_channels)
        if trainable:
            self.weight = nn.Parameter(weight)
        else:
            self.register_buffer("weight", weight)

    def reset_parameters(self):
        nn.init.ones_(self.weight)

    def forward(self, vec):
        if vec.ndim != 4 or vec.shape[1:3] != (self.mmax, 2):
            raise ValueError(f"Expected [N,{self.mmax},2,C], got {tuple(vec.shape)}")
        work = vec.float() if vec.dtype in (torch.float16, torch.bfloat16) else vec
        # Clamp squared norms BEFORE sqrt for finite gradients at zero states.
        eps = 1e-12
        if self.norm_type == "rms":
            scale = work.square().sum(-2, keepdim=True).mean(-1, keepdim=True)
            work = work / scale.clamp_min(eps ** 2).sqrt()
        elif self.norm_type == "max_min":
            norm = torch.linalg.vector_norm(work, dim=-2, keepdim=True)
            low = norm.amin(-1, keepdim=True)
            span = norm.amax(-1, keepdim=True) - low
            span = torch.where(span > 0, span, torch.ones_like(span))
            work = work / norm.clamp_min(eps) * ((norm - low) / span)
        return (work * self.weight.unsqueeze(0).unsqueeze(2)).to(vec.dtype)


class GeometryAwareMessagePassing(MessagePassing):
    """Scalar attention with independent harmonic gates and invariant feedback."""

    def __init__(self, num_heads, hidden_channels, activation, attn_activation,
                 cutoff, vecnorm_type, trainable_vecnorm, edge_update_scale=0.1,
                 last_layer=False, mmax=2, vertex_type="None"):
        super().__init__(aggr="add", node_dim=0)
        if hidden_channels % num_heads:
            raise ValueError("hidden_channels must be divisible by num_heads")
        if vertex_type not in ("None", "Edge", "Node"):
            raise ValueError(f"Unknown vertex_type: {vertex_type}")
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.mmax = mmax
        self.last_layer = last_layer
        self.vertex_type = vertex_type
        self.edge_update_scale = edge_update_scale
        self.harmonics = CircularHarmonics(mmax)
        self.layernorm = nn.LayerNorm(hidden_channels)
        self.vec_layernorm = CircularLayerNorm(
            hidden_channels, trainable_vecnorm, vecnorm_type, mmax
        )
        self.act = act_class_mapping[activation]()
        self.attn_activation = act_class_mapping[attn_activation]()
        for name in ("q_proj", "k_proj", "v_proj", "dk_proj", "dv_proj"):
            setattr(self, name, nn.Linear(hidden_channels, hidden_channels))
        self.vec_proj = FrequencyLinear(hidden_channels, hidden_channels * 3, mmax)
        self.s_proj = nn.Linear(hidden_channels, 2 * mmax * hidden_channels)
        self.vec_dot_proj = nn.Linear(mmax * hidden_channels, hidden_channels, bias=False)
        # Independent residual gates for all frequencies, plus scalar gates.
        self.o_proj = nn.Linear(hidden_channels, (mmax + 2) * hidden_channels)
        if not last_layer:
            self.f_proj = nn.Linear(hidden_channels, hidden_channels)
            self.w_src_proj = FrequencyLinear(hidden_channels, hidden_channels, mmax)
            self.w_trg_proj = FrequencyLinear(hidden_channels, hidden_channels, mmax)
            self.edge_dot_proj = nn.Linear(mmax * hidden_channels, hidden_channels, bias=False)
            self.node_pair_proj = nn.Sequential(
                nn.Linear(4 * hidden_channels, hidden_channels),
                act_class_mapping[activation](),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.edge_gate_proj = nn.Linear(3 * hidden_channels, hidden_channels)
        if vertex_type == "Node":
            self.t_src_proj = FrequencyLinear(hidden_channels, hidden_channels, mmax)
            self.t_trg_proj = FrequencyLinear(hidden_channels, hidden_channels, mmax)
            self.t_dot_proj = nn.Linear(mmax * hidden_channels, hidden_channels, bias=False)
            self.t_gate_proj = nn.Linear(hidden_channels, hidden_channels)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, CircularLayerNorm)):
                module.reset_parameters()

    @staticmethod
    def vector_rejection(vec, direction):
        # Each [2] harmonic is unit length independently (or zero for no direction).
        axis = direction.unsqueeze(-1)
        return vec - (vec * axis).sum(-2, keepdim=True) * axis

    def forward(self, x, vec, edge_index, r_ij, f_ij, d_ij):
        x = self.layernorm(x)
        vec = self.vec_layernorm(vec)
        c = self.hidden_channels
        q = self.q_proj(x).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(-1, self.num_heads, self.head_dim)
        dk = self.act(self.dk_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        dv = self.act(self.dv_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        vec1, vec2, vec3 = self.vec_proj(vec).split(c, dim=-1)
        vec_dot = self.vec_dot_proj((vec1 * vec2).sum(-2).flatten(1))
        aggregated = self.propagate(
            edge_index, q=q, k=k, v=v, dk=dk, dv=dv, vec=vec,
            r_ij=r_ij, d_ij=d_ij, size=None,
        )
        scalar_message, vec_out = aggregated[:2]
        gates = self.o_proj(scalar_message)
        vec_gate = gates[:, :self.mmax * c].reshape(-1, self.mmax, 1, c)
        scalar_gate, scalar_bias = gates[:, self.mmax * c:].split(c, -1)
        dx = vec_dot * scalar_gate + scalar_bias
        if self.vertex_type == "Node":
            dx = dx + aggregated[2] * self.t_gate_proj(scalar_message)
        dvec = vec3 * vec_gate + vec_out
        df = None if self.last_layer else self.edge_updater(
            edge_index, x=scalar_message, vec=vec, d_ij=d_ij, f_ij=f_ij
        )
        return dx, dvec, df

    def message(self, q_i, k_j, v_j, vec_i, vec_j, dk, dv, r_ij, d_ij):
        # Preserve the baseline's raw-distance attention multiplier.
        attn = self.attn_activation((q_i * k_j * dk).sum(-1)) * r_ij.unsqueeze(1)
        scalar = (v_j * dv * attn.unsqueeze(-1)).reshape(-1, self.hidden_channels)
        gates = self.act(self.s_proj(scalar)).reshape(-1, self.mmax, 2, self.hidden_channels)
        s1, s2 = gates.unbind(2)
        direction_message = vec_j * s1.unsqueeze(2) + d_ij.unsqueeze(-1) * s2.unsqueeze(2)
        if self.vertex_type == "Node":
            t1 = self.vector_rejection(self.t_trg_proj(vec_i), d_ij)
            # Retain the baseline's node-local (vec_i on both sides) definition.
            t2 = self.vector_rejection(self.t_src_proj(vec_i), self.harmonics.reverse(d_ij))
            t_dot = self.t_dot_proj((t1 * t2).sum(-2).flatten(1))
            return scalar, direction_message, t_dot
        return scalar, direction_message

    def aggregate(self, features, index, ptr=None, dim_size=None):
        return tuple(scatter(part, index, dim=0, dim_size=dim_size, reduce="sum")
                     for part in features)

    def edge_update(self, x_i, x_j, vec_i, vec_j, d_ij, f_ij):
        w1 = self.vector_rejection(self.w_trg_proj(vec_i), d_ij)
        w2 = self.vector_rejection(self.w_src_proj(vec_j), self.harmonics.reverse(d_ij))
        w_dot = self.edge_dot_proj((w1 * w2).sum(-2).flatten(1))
        geometric_update = self.act(self.f_proj(f_ij)) * w_dot
        pair = torch.cat((x_i, x_j, x_i * x_j, (x_i - x_j).abs()), -1)
        gate = torch.sigmoid(self.edge_gate_proj(torch.cat((f_ij, x_i, x_j), -1)))
        return self.edge_update_scale * gate * (geometric_update + self.node_pair_proj(pair))


class PlanarDistance(Distance):
    """Keep equal-size sampling padding even when self-loop messages are disabled."""

    def __init__(self, cutoff, max_num_neighbors=32, loop=True):
        # The baseline filters loops after padding without filtering its mask.
        # Build padded edges with loops, then filter the message mask consistently.
        super().__init__(cutoff, max_num_neighbors, loop=True)
        self.include_self_loops = loop

    def forward(self, pos, batch, paddings):
        padded, edges, distance, displacement, mask = super().forward(pos, batch, paddings)
        if not self.include_self_loops:
            keep = edges[0] != edges[1]
            edges, distance, displacement = edges[:, keep], distance[keep], displacement[keep]
            mask = mask & (padded[0] != padded[1])
        return padded, edges, distance, displacement, mask


class GeometryAwareGraphTransformerBlock(_BaselineBlock):
    """Reuse baseline graph/image sampling, replacing the directional network."""

    def __init__(self, vecnorm_type="rms", trainable_vecnorm=False, num_heads=4,
                 num_layers=4, hidden_channels=64, num_rbf=6, rbf_type="expnorm",
                 trainable_rbf=False, activation="silu", attn_activation="silu",
                 cutoff=3, max_num_neighbors=50, vertex_type="None", add_loop=True,
                 num_edge_samples=16, edge_update_scale=0.1, mmax=2, eps_dir=1e-8):
        nn.Module.__init__(self)
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.mmax = mmax
        self.hidden_channels = hidden_channels
        self.num_edge_samples = num_edge_samples
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors
        self.circular_harmonics = CircularHarmonics(mmax, eps_dir)
        self.sample_edge_linear = nn.Linear(num_edge_samples * hidden_channels, hidden_channels)
        self.distance = PlanarDistance(cutoff, max_num_neighbors=max_num_neighbors, loop=add_loop)
        self.distance_expansion = rbf_class_mapping[rbf_type](cutoff, num_rbf, trainable_rbf)
        self.neighbor_embedding = NeighborEmbedding(hidden_channels, num_rbf)
        self.edge_embedding = EdgeEmbedding(num_rbf, hidden_channels)
        self.vis_mp_layers = nn.ModuleList([
            GeometryAwareMessagePassing(
                num_heads, hidden_channels, activation, attn_activation, cutoff,
                vecnorm_type, trainable_vecnorm, edge_update_scale,
                last_layer=layer == num_layers - 1, mmax=mmax, vertex_type=vertex_type,
            ) for layer in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(hidden_channels)
        self.vec_out_norm = CircularLayerNorm(hidden_channels, trainable_vecnorm, vecnorm_type, mmax)
        self.reset_parameters()

    def forward(self, feat, graph, batch, paddings, feature_map):
        padded_edges, edge_index, edge_weight, displacement, edge_mask = self.distance(
            graph, batch, paddings
        )
        radial = self.distance_expansion(edge_weight)
        visual = self.sample_edge_attr(padded_edges, graph, batch, feature_map, edge_mask)
        direction = self.circular_harmonics(displacement).to(feat.dtype)
        vec = feat.new_zeros((feat.size(0), self.mmax, 2, feat.size(1)))
        edge_attr = self.edge_embedding(radial, visual)
        feat = self.neighbor_embedding(feat, edge_index, radial)
        for layer in self.vis_mp_layers:
            dx, dvec, dedge = layer(feat, vec, edge_index, edge_weight, edge_attr, direction)
            feat, vec = feat + dx, vec + dvec
            if dedge is not None:
                edge_attr = edge_attr + dedge
        return self.out_norm(feat), self.vec_out_norm(vec), edge_attr, edge_index


class GatedEquivariantBlock(nn.Module):
    """Read each frequency's norm separately; gate each state independently."""

    def __init__(self, hidden_channels, out_channels, intermediate_channels=None,
                 activation="silu", scalar_activation=False, mmax=2):
        super().__init__()
        self.mmax = mmax
        self.out_channels = out_channels
        self.vec1_proj = FrequencyLinear(hidden_channels, hidden_channels, mmax)
        self.vec2_proj = FrequencyLinear(hidden_channels, out_channels, mmax)
        self.update_net = nn.Sequential(
            nn.Linear((mmax + 1) * hidden_channels, intermediate_channels or hidden_channels),
            act_class_mapping[activation](),
            nn.Linear(intermediate_channels or hidden_channels, (mmax + 1) * out_channels),
        )
        self.act = act_class_mapping[activation]() if scalar_activation else None
        self.reset_parameters()

    def reset_parameters(self):
        self.vec1_proj.reset_parameters()
        self.vec2_proj.reset_parameters()
        for layer in self.update_net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x, v):
        invariant = torch.linalg.vector_norm(self.vec1_proj(v), dim=-2).flatten(1)
        output = self.update_net(torch.cat((x, invariant), -1))
        x = output[:, :self.out_channels]
        gates = output[:, self.out_channels:].reshape(-1, self.mmax, 1, self.out_channels)
        v = self.vec2_proj(v) * gates
        return (self.act(x) if self.act is not None else x), v


class EquivariantScalar(nn.Module):
    def __init__(self, hidden_channels, activation="silu", mmax=2):
        super().__init__()
        self.output_network = nn.ModuleList([
            GatedEquivariantBlock(hidden_channels, hidden_channels, activation=activation,
                                  scalar_activation=True, mmax=mmax),
            GatedEquivariantBlock(hidden_channels, hidden_channels, activation=activation,
                                  mmax=mmax),
        ])

    def reset_parameters(self):
        for layer in self.output_network:
            layer.reset_parameters()

    def forward(self, x, v):
        for layer in self.output_network:
            x, v = layer(x, v)
        return x + v.sum() * 0


class GeometryAwareGraphTransformer(_BaselineTransformer):
    """Drop-in outer forward/forward_with_edges interface; new parameter shapes."""

    def __init__(self, config):
        nn.Module.__init__(self)
        self.representation_model = GeometryAwareGraphTransformerBlock(**config.graph_transformer_params)
        output_params = dict(config.output_params)
        mmax = output_params.pop("mmax", self.representation_model.mmax)
        if mmax != self.representation_model.mmax:
            raise ValueError("output_params.mmax must match graph_transformer_params.mmax")
        self.output_model = EquivariantScalar(mmax=mmax, **output_params)
        self.reset_parameters()
