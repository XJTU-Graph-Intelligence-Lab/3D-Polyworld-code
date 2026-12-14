from functools import partial

import torch
import torch.nn as nn

from models.backbone.sam.segment_anything.modeling import ImageEncoderViT
from models.backbone.sam.segment_anything.modeling.common import LayerNorm2d


class PolySAMBackboneDetV2(nn.Module):
    """
    V2 CHANGE:
    This file is a local adapter copy of the detector backbone design used in
    poly_building_2/main_det_v2.py and main_det_bottom_v2.py.

    We keep it local to BONAI_rf_dust so that:
    1. the original BONAI_rf_dust files remain untouched;
    2. we avoid cross-project import conflicts between multiple top-level `models`
       packages;
    3. roof / foot detector backbones can be instantiated independently as
       feature-backbone and coord-backbone.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        if config.sam_version == "vit_b_on_sam_road":
            image_size = 512
        elif config.sam_version == "vit_b_on_crowdai":
            image_size = 320
        else:
            raise NotImplementedError(f"Unsupported sam_version: {config.sam_version}")

        encoder_embed_dim = 768
        encoder_depth = 12
        encoder_num_heads = 12
        encoder_global_attn_indexes = [2, 5, 8, 11]
        vit_patch_size = 16
        prompt_embed_dim = 256

        self.image_encoder = ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
        )

        activation = nn.GELU
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(prompt_embed_dim, 196, kernel_size=4, stride=2, padding=1),
            LayerNorm2d(196),
            activation(),
            nn.ConvTranspose2d(196, 128, kernel_size=4, stride=2, padding=1),
            LayerNorm2d(128),
            activation(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            LayerNorm2d(64),
            activation(),
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
        )

        self.mask_head = self._make_head()
        self.corner_head = self._make_head()
        self.gaussian_head = self._make_head()

    def _make_head(self):
        return nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0, bias=True),
        )

    def load_pretrained(self, model_path, device, freeze_encoder=False):
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        model_state = self.state_dict()
        filtered_state = {}
        for key, value in state_dict.items():
            if key in model_state and model_state[key].shape == value.shape:
                filtered_state[key] = value

        missing, unexpected = self.load_state_dict(filtered_state, strict=False)
        print(
            f"[PolySAMBackboneDetV2] loaded {len(filtered_state)} keys from {model_path}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )

        if freeze_encoder:
            for param in self.image_encoder.parameters():
                param.requires_grad = False

    def freeze_all(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def forward(self, rgb):
        x = self.image_encoder(rgb)
        features = self.decoder(x)
        outputs = {
            "building_mask_logit": self.mask_head(features),
            "corner_binary_logit": self.corner_head(features),
            "corner_gaussian_logit": self.gaussian_head(features),
        }
        return features, outputs
