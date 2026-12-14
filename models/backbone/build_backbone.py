from models.backbone.sam_backbone import SAM_backbone
from models.backbone.sam_backbone_det_v2 import SAMBackboneDetV2
def build_backbone(cfg):
    if cfg.type == "SAM_backbone":
        model = SAM_backbone(cfg)
        return model
    elif cfg.type == "SAMBackboneDetV2":
        model = SAMBackboneDetV2(cfg)
        return model
    else:
        raise NotImplementedError