"""Opt-in factory with the same configuration type names as the baseline."""

from ..build_gnn import build_graph_transformer as _build_baseline
from .model import GeometryAwareGraphTransformer


def build_graph_transformer(cfg):
    if cfg.type in ("geometry_aware_graph_transformer",
                    "edge_augmented_geometry_aware_graph_transformer"):
        return GeometryAwareGraphTransformer(cfg)
    return _build_baseline(cfg)


def build_gnn(cfg):
    return build_graph_transformer(cfg)
