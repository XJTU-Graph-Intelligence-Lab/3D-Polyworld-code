"""Integration checks using the actual B2/NMS/score heads and a small image encoder."""

import json

import numpy as np
import pytest
import torch
from box import Box
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import models.roof_anchored_topology_reasoner as roof_module
from models.edge_augmented_roof_topology_reasoner import EdgeAugmentedRoofTopologyReasoner
from training.train_roof_anchored_topology import (
    collate_fn, compute_edge_aux_loss, evaluate_nms_edge_aux, forward_roof_batch,
)


class TinyBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.features = nn.Conv2d(3, 8, 1)
        self.detector = nn.Conv2d(8, 1, 1)

    def forward(self, image):
        features = self.features(image)
        return features, {"corner_gaussian_logit": self.detector(features)}


@pytest.fixture
def setup_model_and_batch(monkeypatch):
    torch.manual_seed(7)
    monkeypatch.setattr(roof_module, "PolySAMBackboneDetV2", TinyBackbone)
    model = EdgeAugmentedRoofTopologyReasoner(
        feature_backbone_cfg=Box({}), coord_backbone_cfg=Box({}),
        gnn_cfg=Box(dict(
            type="edge_augmented_geometry_aware_graph_transformer",
            implementation="circular_harmonics_b2",
            graph_transformer_params=dict(
                hidden_channels=8, num_heads=2, num_layers=2, num_rbf=4,
                num_edge_samples=3, max_num_neighbors=4, cutoff=3, mmax=2,
            ),
            output_params=dict(hidden_channels=8),
            edge_score=dict(scale=0.3, hidden_channels=8),
        )),
        score_in_channels=16, nms_num=4, correction_radius=.05,
        sorted_nms_graph=15, sinkhorn_iterations=5, device=torch.device("cpu"),
        freeze_all=False,
    )
    samples = []
    for image_id in (11, 12):
        points = np.array([[1, 2], [5, 2], [4, 6]])
        index = {tuple(point): i for i, point in enumerate(points)}
        permutation = torch.zeros(4, 4)
        permutation[torch.arange(4), torch.tensor([1, 2, 0, 3])] = 1
        mask = torch.zeros(8, 8)
        mask[points[:, 0], points[:, 1]] = 1
        samples.append((
            torch.randn(3, 8, 8), points, index, permutation,
            points.copy(), index.copy(), torch.eye(8), torch.zeros(8, 8),
            mask, mask.clone(), torch.tensor(image_id),
        ))
    return model, collate_fn(samples)


def losses_for_batch(outputs, batch):
    det = nn.functional.binary_cross_entropy_with_logits(
        outputs["det_logits"].squeeze(1), torch.stack(batch[8])
    )
    match = -outputs["sinkhorn_log_prob"][torch.stack(batch[3]) == 1].mean()
    edge = compute_edge_aux_loss(
        outputs["edge_aux"], torch.stack(batch[3]), outputs["valid_mask"], pos_weight=2,
    )
    return det, match, edge


def test_forward_returns_aux_and_detector_has_gradient(setup_model_and_batch):
    model, batch = setup_model_and_batch
    calls = []
    handle = model.edge_score_head.register_forward_hook(lambda *args: calls.append(1))
    outputs = forward_roof_batch(model, batch, "cpu", 15, 4)
    handle.remove()
    assert len(calls) == 1  # shared logits for dense scores and auxiliary loss
    assert outputs["det_logits"].requires_grad
    assert not outputs["graph"].requires_grad
    assert outputs["edge_aux"]["edge_logits"].shape == (
        outputs["edge_aux"]["edge_index"].shape[1],
    )
    det, match, edge = losses_for_batch(outputs, batch)
    det.backward(retain_graph=True)
    grad = model.coord_backbone.detector.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    (det + match + .1 * edge).backward()
    for module in (model.coord_backbone, model.feature_backbone.features,
                   model.edge_score_head, model.gnn):
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
        assert sum(grad.abs().sum() for grad in gradients) > 0


def test_validation_and_predict_use_dictionary_api(setup_model_and_batch, tmp_path):
    model, batch = setup_model_and_batch
    model.train()
    mean_before = model.score_clock.bn1.running_mean.clone()
    result = tmp_path / "predictions.json"
    metrics = evaluate_nms_edge_aux(
        [batch], model, nn.BCEWithLogitsLoss(), result, "cpu", edge_aux_pos_weight=2,
    )
    assert len(metrics) == 3 and all(np.isfinite(metrics))
    assert model.training
    torch.testing.assert_close(mean_before, model.score_clock.bn1.running_mean)
    annotations = json.loads(result.read_text())
    assert isinstance(annotations, list)
    for annotation in annotations:
        assert annotation["image_id"] in (11, 12)
        assert len(annotation["segmentation"][0]) >= 8
    model.eval()
    images = torch.stack(batch[0])
    predicted = model.predict(image=images)
    assert "valid_mask" in predicted and "edge_aux" in predicted
    assert not predicted["det_logits"].requires_grad
    # Preserve the explicit five-argument API used by the full 3D model.
    legacy = model.predict(images, batch[1], batch[2], 15, 4)
    torch.testing.assert_close(predicted["scores"], legacy["scores"])


def test_two_ddp_training_steps(setup_model_and_batch, tmp_path):
    if not dist.is_gloo_available():
        pytest.skip("Gloo unavailable")
    model, batch = setup_model_and_batch
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1,
    )
    try:
        wrapped = DistributedDataParallel(model, find_unused_parameters=True)
        optimizer = torch.optim.Adam(wrapped.parameters(), lr=1e-3)
        for _ in range(2):
            outputs = forward_roof_batch(wrapped, batch, "cpu", 15, 4)
            det, match, edge = losses_for_batch(outputs, batch)
            optimizer.zero_grad(set_to_none=True)
            (det + match + .1 * edge).backward()
            optimizer.step()
        # Also check the wrapped validation branch and distributed result writer.
        result = tmp_path / "ddp_predictions.json"
        metrics = evaluate_nms_edge_aux(
            [batch], wrapped, nn.BCEWithLogitsLoss(), result, "cpu", edge_aux_pos_weight=2,
        )
        assert all(np.isfinite(metrics)) and result.is_file()
    finally:
        dist.destroy_process_group()


def test_auxiliary_loss_ignores_cross_graph_edges():
    logits = torch.tensor([.4, -.3], requires_grad=True)
    labels = torch.eye(2).repeat(2, 1, 1)
    # 0->1 is valid; 0->3 crosses batch graphs and must not be supervised as 0->1.
    aux = {"edge_logits": logits, "edge_index": torch.tensor([[0, 0], [1, 3]])}
    loss = compute_edge_aux_loss(aux, labels, torch.ones(2, 2, dtype=torch.bool))
    loss.backward()
    assert logits.grad[0] != 0 and logits.grad[1] == 0
