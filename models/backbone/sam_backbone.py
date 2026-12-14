from models.backbone.sam.segment_anything.modeling import ImageEncoderViT
from models.backbone.sam.segment_anything.modeling.common import LayerNorm2d

# from sam.segment_anything.modeling import ImageEncoderViT
# from sam.segment_anything.modeling.common import LayerNorm2d



import torch.nn as nn
from functools import partial
import torch

class SAM_backbone(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            
            if config.sam_version == 'vit_b_on_sam_road':
                image_size = 512
            elif config.sam_version == 'vit_b_on_crowdai':
                image_size = 320
            else:
                raise NotImplementedError
            
            encoder_embed_dim=768
            encoder_depth=12
            encoder_num_heads=12
            encoder_global_attn_indexes=[2, 5, 8, 11]
            vit_patch_size = 16
            prompt_embed_dim = 256
            # SAM default is 1024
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
                out_chans=prompt_embed_dim)
            
            # SAM default is 1024
            encoder_output_dim = prompt_embed_dim


            activation = nn.GELU
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(encoder_output_dim, 196, kernel_size=4, stride=2,padding=1),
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
            self.head = nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0, bias=True),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0, bias=True),
            )
        #     if config.load_pretrained:
        #          self.load_pretrained(config.pretrained_model_path)
        # def load_pretrained(self, model_path):
        #     self.image_encoder.load_state_dict(torch.load(model_path,weights_only=True), strict=False)
        #     print('预训练权重加载完毕！')
      
        def forward(self, rbg):
            x = self.image_encoder(rbg)
            feature = self.decoder(x)
            logit = self.head(feature)
            return feature,logit
# if __name__ == '__main__':
    # model = SAMImageEncoder('vit_b_on_sam_road')
    # print(model)
    # img = torch.randn(1,3,512,512)
    # x,logit = model(img)
    # print(x.shape,logit.shape)