"""Building geometric graph dataset with per-building instance metadata.

This keeps the compact sample layout used by the inference demo and appends
one metadata dictionary at the end. The metadata provides ``instances`` for
building-completeness metrics.
"""

from data.graph_dataset_geometry import GraphGeometryDatasetBase, collate_fn


class BuildingGraphDataset(GraphGeometryDatasetBase):
    pass


def build_building_graph_dataset(**kwargs):
    return BuildingGraphDataset(**kwargs)
