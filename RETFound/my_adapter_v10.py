import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
import torch.utils.model_zoo as model_zoo

__all__ = ['ResNet', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
           'resnet152']

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}

class Bottleneck_Baseline(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck_Baseline, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class ResNet_Baseline(nn.Module):

    def __init__(self, block, layers):
        self.inplanes = 64
        super(ResNet_Baseline, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)

        return x

def resnet50_baseline(pretrained=False):
    """Constructs a Modified ResNet-50 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet_Baseline(Bottleneck_Baseline, [3, 4, 6, 3])
    if pretrained:
        model = load_pretrained_weights(model, 'resnet50')
    return model

def load_pretrained_weights(model, name):
    pretrained_dict = model_zoo.load_url(model_urls[name])
    model.load_state_dict(pretrained_dict, strict=False)
    return model

from collections import OrderedDict
def genmodel_resnet(ckpt=None):
    model = resnet50_baseline()
    
    if ckpt == None:
        return model
    ckptdir = ckpt
    checkpoint_model = torch.load(ckptdir)
    state_dict = model.state_dict()

    newdict = OrderedDict()
    for k,v in checkpoint_model.items():
        if k not in state_dict:
            continue
        newdict[k.replace("module.","")]=v
    model.load_state_dict(newdict)
    return model

class PAFN(nn.Module):
    "Parallel Attention Fusion Network"
    # def __init__(self, features, M: int = 2, G: int = 32, r: int = 16, stride: int = 1, L: int = 32):
    # def __init__(self, features, M: int = 2, G: int = 128, d: int = 64, stride: int = 1):
    def __init__(self, features, M: int = 2, G: int = 32, d: int = 32, stride: int = 1):
        super().__init__()
        # d = int(max(features / r, L))
        self.M = M
        self.features = features
        # 1.split
        self.convs = nn.ModuleList([])
        for i in range(M):
            self.convs.append(nn.Sequential(
                nn.Conv2d(features, features, kernel_size=3, stride=stride, padding=1+i, dilation=1+i, groups=G, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True)
            ))
        # 2.fuse
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(features, d, kernel_size=1, stride=1, bias=False),
                                nn.BatchNorm2d(d),
                                nn.ReLU(inplace=True))
        # 3.select
        self.fcs = nn.ModuleList([])
        for i in range(M):
            self.fcs.append(
                 nn.Conv2d(d, features, kernel_size=1, stride=1)
            )
        self.softmax = nn.Softmax(dim=1)
        
        # Additional modifications
        self.attention = nn.Sequential(
            nn.Conv2d(features, 1, kernel_size=1, stride=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size = x.shape[0]
        w = int(x.shape[1] ** 0.5)
        x = x.permute(0, 2, 1).contiguous().view(x.shape[0], x.shape[-1], w, w)
        
        # 1.split
        feats_lst = [conv(x) for conv in self.convs]

        feats = torch.cat(feats_lst, dim=1)
        # print(feats.shape)
        feats = feats.view(batch_size, self.M, self.features, feats.shape[2], feats.shape[3])
        
        # 2.fuse
        feats_U = torch.sum(feats, dim=1)
        
        feats_S = self.gap(feats_U)

        feats_Z = self.fc(feats_S)
       
        
        # 3.select
        attention_vectors = [fc(feats_Z) for fc in self.fcs]

        attention_vectors = torch.cat(attention_vectors, dim=1)
        attention_vectors = attention_vectors.view(batch_size, self.M, self.features, 1, 1)
        attention_vectors = self.softmax(attention_vectors)
        feats_V = torch.sum(feats * attention_vectors, dim=1)
        
        # Apply attention to fused features
        attention_map = self.attention(feats_U)
        feats_att = feats_U * attention_map
        # Combine features with residual and attention
        feats_combined = feats_att + feats_V
        
        return feats_combined.flatten(2).transpose(1, 2)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super(SelfAttention, self).__init__()
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        residual_x = x
        # 将输入x的维度从BCWH转换为BWHC
        x = x.permute(0, 2, 3, 1).contiguous()

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        attn_weights = torch.matmul(q, k.transpose(2, 3))
        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attended_values = torch.matmul(attn_weights, v)
        
        # 将输出attended_values的维度从BWHC转换回BCWH
        attended_values = attended_values.permute(0, 3, 1, 2).contiguous()

        return residual_x + attended_values

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, return_attention=False):
        y, attn = self.attn(self.norm1(x))
        if return_attention:
            return attn
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class MyAdapter(nn.Module):
    """ MyAdapter """
    def __init__(self, embed_dim=384, depth=3, num_heads=6, mlp_ratio=4., 
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.res = genmodel_resnet(ckpt="resnet50-19c8e357.pth")
        self.num_features = self.embed_dim = embed_dim

        self.fea_encode = nn.Sequential(
                nn.Conv2d(
                    256, embed_dim, kernel_size=4, stride=4),
        )
        self.mapping = nn.Sequential(
                nn.Conv2d(
                    embed_dim, 1024, kernel_size=1, stride=1),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        # self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.lst = [0, 1, 2]
        self.sk_lst_p = nn.ModuleList()
        for i, ps in enumerate(self.lst):
            in_dim = embed_dim
            stem_p = nn.Sequential(PAFN(in_dim, M=2))
            self.sk_lst_p.append(stem_p)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # trunc_normal_(self.pos_embed, std=.02)
        # trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def prepare_tokens(self, x):

        B = x.shape[0]
        # add the [CLS] token to the embed patch tokens
        # cls_tokens = self.cls_token.expand(B, -1, -1)
        # x = torch.cat((cls_tokens, x), dim=1)

        # add positional encoding to each token
        # x = x + self.pos_embed

        return self.pos_drop(x)

    def forward(self, x):
        
        x = self.fea_encode(self.res(x))
        in_shape = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.prepare_tokens(x)
        idx = 0
        for i, blk in enumerate(self.blocks):
            
            x = blk(x)
            if i in self.lst:
                x = x + self.sk_lst_p[idx](x)
                idx += 1
            
        x = self.norm(x)
        # x = x[:, 1:].transpose(1, 2).view(in_shape)
        x = x.transpose(1, 2).view(in_shape)
        x = self.avgpool(self.mapping(x)).view(x.shape[0], -1)
        return x

if __name__ == '__main__':
    torch.manual_seed(seed=88)
    device = torch.device("cuda")
    x = torch.randn(4, 3, 224, 224)
    model = MyAdapter()
    for param in model.res.parameters():
        param.requires_grad = False

    for param in model.parameters():
        param.requires_grad = False
    
    for param in model.sk_lst_p.parameters():
        param.requires_grad = True
    print(model)

    model.to(device)
    out = model(x.to(device))
    print(out.shape)
    n_parameters_0 = sum(p.numel() for p in model.parameters())
    print(n_parameters_0)
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))


    # from PIL import Image
    # import numpy as np
    # from torchvision import transforms
    # from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    # mean,std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    # transform = transforms.Compose([
    #                 transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC),
    #                 # transforms.CenterCrop(256),
    #                 transforms.ToTensor(),
    #                 transforms.Normalize(mean=mean, std=std)],
    #             )
    # sample = Image.open("./RETFound_MAE/png/img4.png").convert('RGB')
    # sample = transform(sample).unsqueeze(0)
    # model = genmodel_resnet(ckpt="resnet50-19c8e357.pth")
    # model.to(device)
    # out = model(sample.to(device)).squeeze(0).cpu().detach().numpy()
    # # np.save("./RETFound_MAE/png/img4.npy", out)

