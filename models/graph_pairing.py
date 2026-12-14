import torch


def build_roof_foot_pair_features(roof_features, footprint_features):
    """Build pairwise roof-footprint feature tensors for side-edge scoring."""
    channels, num_roof = roof_features.shape
    _, num_footprint = footprint_features.shape

    roof_expanded = roof_features.unsqueeze(-1)
    footprint_expanded = footprint_features.unsqueeze(-2)

    roof_pair = roof_expanded.expand(-1, num_roof, num_footprint)
    footprint_pair = footprint_expanded.expand(-1, num_roof, num_footprint)
    return torch.cat([roof_pair, footprint_pair], dim=0).unsqueeze(0)
