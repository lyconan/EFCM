import torch
import models_vit
from util.pos_embed import interpolate_pos_embed

def genmodel_vit_large(ckpt='pretrain_model/RETFound_cfp_weights.pth'):
    # call the model
    model = models_vit.__dict__['vit_large_patch16'](
        num_classes=0,
        drop_path_rate=0.0,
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

    model = genmodel_vit_large(ckpt='pretrain_model/RETFound_cfp_weights.pth')
    
    print("Model = %s" % str(model))

    x = torch.randn(2, 3, 224, 224)
    
    model.to(device)
    out = model(x.to(device))
    print(out.shape)
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))
