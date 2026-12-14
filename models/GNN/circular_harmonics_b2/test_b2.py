"""Run from the release directory: python -m pytest models/GNN/circular_harmonics_b2/test_b2.py -q"""

from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from .model import (
    CircularHarmonics, CircularLayerNorm, EquivariantScalar,
    GeometryAwareGraphTransformer, GeometryAwareGraphTransformerBlock,
    GeometryAwareMessagePassing,
)
from .build_gnn import build_gnn


def rotation(angle, dtype=torch.float64):
    angle = torch.tensor(angle, dtype=dtype)
    c, s = angle.cos(), angle.sin()
    return torch.stack((torch.stack((c, -s)), torch.stack((s, c))))


def transform_state(state, angle, reflect=False):
    matrices = torch.stack([rotation((m + 1) * angle, state.dtype)
                            for m in range(state.shape[1])])
    if reflect:
        matrices = matrices @ torch.diag(state.new_tensor([1., -1.]))
    return torch.einsum("mab,nmbc->nmac", matrices, state)


@pytest.mark.parametrize("mmax", [1, 2])
def test_harmonics_rotation_parity_and_degenerate_edges(mmax):
    torch.manual_seed(1)
    encoder = CircularHarmonics(mmax).double()
    displacement = torch.randn(20, 2, dtype=torch.float64, requires_grad=True)
    h = encoder(displacement)
    actual = encoder(displacement @ rotation(.713).T)
    expected = transform_state(h.unsqueeze(-1), .713).squeeze(-1)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(encoder(-displacement), encoder.reverse(h))
    zeros = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
    zero_h = encoder(zeros)
    assert torch.count_nonzero(zero_h) == 0
    zero_h.sum().backward()
    assert torch.isfinite(zeros.grad).all()
    h.sum().backward()
    assert torch.isfinite(displacement.grad).all()
    tiny = displacement.detach() * 1e-20
    assert torch.count_nonzero(encoder(tiny)) == 0


@pytest.mark.parametrize("norm_type", ["rms", "max_min", "none"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_norm_zero_gradient_and_frequency_equivariance(norm_type, dtype):
    torch.manual_seed(2)
    norm = CircularLayerNorm(8, True, norm_type, 2)
    vec = torch.randn(5, 2, 2, 8, dtype=dtype)
    vec[0] = 0
    vec.requires_grad_()
    out = norm(vec)
    assert out.dtype == dtype
    out.float().square().sum().backward()
    assert torch.isfinite(vec.grad).all()
    # Equivariance tested in double precision, independently of quantization.
    norm = norm.double()
    vec = vec.detach().double()
    torch.testing.assert_close(norm(transform_state(vec, .49)), transform_state(norm(vec), .49))


@pytest.mark.parametrize("vertex_type", ["None", "Edge", "Node"])
@pytest.mark.parametrize("mmax", [1, 2])
@pytest.mark.parametrize("reflect", [False, True])
def test_message_stack_and_readout_equivariance(vertex_type, mmax, reflect):
    torch.manual_seed(3)
    n, c = 5, 8
    pos = torch.randn(n, 2, dtype=torch.float64)
    edges = torch.cartesian_prod(torch.arange(n), torch.arange(n)).T.contiguous()
    displacement = pos[edges[0]] - pos[edges[1]]
    distances = displacement.norm(dim=-1)
    h = CircularHarmonics(mmax).double()(displacement)
    x = torch.randn(n, c, dtype=torch.float64, requires_grad=True)
    # Nonzero initial state exercises every frequency's projection and rejection.
    vec = torch.randn(n, mmax, 2, c, dtype=torch.float64, requires_grad=True)
    edge_attr = torch.randn(edges.shape[1], c, dtype=torch.float64, requires_grad=True)
    layers = torch.nn.ModuleList([
        GeometryAwareMessagePassing(2, c, "silu", "silu", 3, "rms", True,
                                    last_layer=last, mmax=mmax, vertex_type=vertex_type)
        for last in (False, True)
    ]).double()
    readout = EquivariantScalar(c, mmax=mmax).double()

    def run(scalar, state, direction):
        edge = edge_attr
        for layer in layers:
            dx, dv, de = layer(scalar, state, edges, distances, edge, direction)
            scalar, state = scalar + dx, state + dv
            if de is not None:
                edge = edge + de
        return scalar, state, edge, readout(scalar, state)

    original = run(x, vec, h)
    rotated = run(x, transform_state(vec, .713, reflect),
                  transform_state(h.unsqueeze(-1), .713, reflect).squeeze(-1))
    for index in (0, 2, 3):
        torch.testing.assert_close(rotated[index], original[index], atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(rotated[1], transform_state(original[1], .713, reflect),
                               atol=1e-9, rtol=1e-9)
    sum(value.square().mean() for value in original).backward()
    for value in (x, vec, edge_attr):
        assert value.grad is not None and torch.isfinite(value.grad).all()
    for model in (layers, readout):
        for name, param in model.named_parameters():
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name


def make_config(mmax=2, vertex_type="None", add_loop=True):
    return SimpleNamespace(
        type="edge_augmented_geometry_aware_graph_transformer",
        graph_transformer_params=dict(
            hidden_channels=8, num_heads=2, num_layers=2, num_rbf=4,
            num_edge_samples=3, max_num_neighbors=4, cutoff=3,
            mmax=mmax, vertex_type=vertex_type, add_loop=add_loop,
        ),
        output_params=dict(hidden_channels=8),
    )


@pytest.mark.parametrize("vertex_type", ["None", "Edge", "Node"])
@pytest.mark.parametrize("add_loop", [False, True])
def test_full_model_with_padding_backward_and_checkpoint(vertex_type, add_loop):
    torch.manual_seed(4)
    config = make_config(vertex_type=vertex_type, add_loop=add_loop)
    model = build_gnn(config)
    assert isinstance(model, GeometryAwareGraphTransformer)
    features = torch.randn(2, 8, 5, requires_grad=True)
    pos = torch.rand(2, 5, 2) * 2 - 1
    pos[0, 1] = pos[0, 0]  # distinct vertices with coincident coordinates
    image_features = torch.randn(2, 8, 8, 8, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, False], [True] * 5])
    out, edge_attr, edges = model.forward_with_edges(features, pos, image_features, mask)
    assert out.shape == features.shape
    assert edge_attr.shape == (edges.shape[1], 8)
    assert mask.flatten()[edges].all()
    assert torch.equal(edges[0] // 5, edges[1] // 5)
    if not add_loop:
        assert (edges[0] != edges[1]).all()
    loss = out.square().mean() + edge_attr.square().mean()
    loss.backward()
    for value in (features, image_features):
        assert value.grad is not None and torch.isfinite(value.grad).all()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    clone = GeometryAwareGraphTransformer(config)
    clone.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        cloned, offset = clone(features, pos, image_features, mask)
        torch.testing.assert_close(cloned, out)
        assert offset is None


def test_mmax1_interface_and_output_mismatch():
    config = make_config(mmax=1)
    model = GeometryAwareGraphTransformer(config)
    assert model.representation_model.mmax == 1
    config.output_params["mmax"] = 2
    with pytest.raises(ValueError, match="must match"):
        GeometryAwareGraphTransformer(config)
    with pytest.raises(ValueError, match="mmax"):
        GeometryAwareGraphTransformerBlock(mmax=3)


@pytest.mark.parametrize("b2", [False, True])
def test_training_config_routes_through_main_factory(b2):
    import yaml
    from box import Box
    from ..build_gnn import build_gnn as build_main
    from ..geometry_aware_graph_transformer import GeometryAwareGraphTransformer as Baseline

    suffix = "_b2" if b2 else ""
    config_file = (Path(__file__).resolve().parents[3] / "training" / "configs" /
                   f"train_roof_anchored_topology_bonai{suffix}.yaml")
    config = Box(yaml.safe_load(config_file.read_text()))
    model = build_main(config.model.gnn)
    assert type(model) is (GeometryAwareGraphTransformer if b2 else Baseline)
    if b2:
        assert model.representation_model.mmax == 2
        assert config.model.gnn.edge_score.scale == 0.3
