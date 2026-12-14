from models.GNN.geometry_aware_graph_transformer import GeometryAwareGraphTransformer
from models.GNN.roof_conditioned_side_graph_transformer import (
    RoofConditionedSideGraphTransformer,
)


def build_graph_transformer(cfg):
    implementation = getattr(cfg, "implementation", "baseline")
    if implementation == "circular_harmonics_b2":
        if cfg.type not in {
            "geometry_aware_graph_transformer",
            "edge_augmented_geometry_aware_graph_transformer",
        }:
            raise ValueError(f"B2 does not support GNN type: {cfg.type}")
        from models.GNN.circular_harmonics_b2 import (
            GeometryAwareGraphTransformer as CircularGraphTransformer,
        )
        return CircularGraphTransformer(cfg)
    if implementation != "baseline":
        raise ValueError(f"Unknown GNN implementation: {implementation}")
    if cfg.type == "geometry_aware_graph_transformer":
        return GeometryAwareGraphTransformer(cfg)
    if cfg.type == "edge_augmented_geometry_aware_graph_transformer":
        return GeometryAwareGraphTransformer(cfg)
    if cfg.type == "roof_conditioned_side_graph_transformer":
        return RoofConditionedSideGraphTransformer(cfg)
    raise NotImplementedError(cfg.type)


def build_gnn(cfg):
    return build_graph_transformer(cfg)
