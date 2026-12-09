import torch
import torch.nn as nn
from util.pos_embed import interpolate_pos_embed
from functools import partial
import timm.models.vision_transformer
import ml_collections

class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, global_pool=False, **kwargs):
        super(VisionTransformer, self).__init__(**kwargs)

        self.global_pool = global_pool
        if self.global_pool:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)

            del self.norm  # remove the original norm

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)  # global pool without cls token
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]

        return outcome


def vit_base_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

def genmodel_MRM(ckpt='./MRM.pth'):
    # call the model
    model = vit_base_patch16(
        num_classes=0,
        drop_path_rate=0.1,
        global_pool=False,
    )
    # load RETFound weights
    checkpoint = torch.load(ckpt, map_location='cpu')
    checkpoint_model = checkpoint['model']
    state_dict = model.state_dict()
    
    for k in ['head.weight', 'head.bias']:
        if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
            print(f"Removing key {k} from pretrained checkpoint")
            del checkpoint_model[k]

    # interpolate position embedding
    interpolate_pos_embed(model, checkpoint_model)

    # load pre-trained model
    msg = model.load_state_dict(checkpoint_model, strict=False)
    return model


if __name__ == '__main__':
    torch.manual_seed(seed=88)
    device = torch.device("cuda")

    model = genmodel_MRM(ckpt='./MRM.pth')
    
    print("Model = %s" % str(model))

    x = torch.randn(2, 3, 224, 224)
    
    model.to(device)
    out = model(x.to(device))
    print(out.shape)
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))
