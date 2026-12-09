from functools import partial
import math
import torch
import torch.nn as nn
from easydict import EasyDict
import timm.models.vision_transformer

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


def vit_large_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
        
    # =========================================================================
    # --- ADDED: 修复 ptflops 计算 MACs 时报 'head_dim' 缺失的 Bug ---
    # 为所有的 Attention 模块动态注入 head_dim 属性，满足 ptflops 的源码断言
    # =========================================================================
    for m in model.modules():
        if isinstance(m, timm.models.vision_transformer.Attention):
            if not hasattr(m, 'head_dim'):
                m.head_dim = model.embed_dim // m.num_heads
    # =========================================================================
    
    return model


######adaptformer
def forward_block(self, x):
    x = x + self.drop_path(self.attn(self.norm1(x)))
    adapt_x = self.adaptmlp(x, add_residual=False)
    residual = x
    x = self.drop_path(self.mlp(self.norm2(x)))
    x = x + adapt_x
    x = residual + x
    return x

class Adapter(nn.Module):
    def __init__(self,
                 config=None,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="bert",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        self.n_embd = config.d_model if d_model is None else d_model
        self.down_size = config.attn_bn if bottleneck is None else bottleneck

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output

def set_adapter(model, ffn_num=64):
    tuning_config = EasyDict(
        # AdaptFormer
        ffn_adapt="True",
        ffn_option="parallel",
        ffn_adapter_layernorm_option="none",
        ffn_adapter_init_option="lora",
        ffn_adapter_scalar="0.1",
        ffn_num=ffn_num,
        d_model=1024,
    )
    for layer in model.children():
        if type(layer) == timm.models.vision_transformer.Block:
            layer.adaptmlp = Adapter(tuning_config, dropout=0.1, bottleneck=tuning_config.ffn_num,
                                    init_option=tuning_config.ffn_adapter_init_option,
                                    adapter_scalar=tuning_config.ffn_adapter_scalar,
                                    adapter_layernorm_option=tuning_config.ffn_adapter_layernorm_option,
                                    )
            bound_method = forward_block.__get__(layer, layer.__class__)
            setattr(layer, 'forward', bound_method)
        elif len(list(layer.children())) != 0:
            set_adapter(layer)

######lora
def forward_attn(self, x):
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    delta_q = self.lora_q(x).reshape(B, N, 1, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4) * self.s
    delta_v = self.lora_v(x).reshape(B, N, 1, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4) * self.s
    q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)
    q, v = q + delta_q[0], v + delta_v[0]
    attn = (q @ k.transpose(-2, -1)) * self.scale
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)

    x = (attn @ v).transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x

class Adapter_lora(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.adapter_down = nn.Linear(1024, dim, bias=False)
        self.adapter_up = nn.Linear(dim, 1024, bias=False)
        nn.init.zeros_(self.adapter_up.weight)
        
        self.act = nn.Identity()
        self.dropout = nn.Dropout(0.1)
        self.dim = dim

    def forward(self, x):
        B, N, C = x.shape
        x_down = self.adapter_down(x)  # equivalent to 1 * 1 Conv
        x_down = self.act(x_down)
        x_down = self.dropout(x_down)
        x_up = self.adapter_up(x_down)  # equivalent to 1 * 1 Conv
        return x_up


def set_lora(model, dim=32, s=1):
    for layer in model.children():
        if type(layer) == timm.models.vision_transformer.Attention:
            layer.lora_q = Adapter_lora(dim)
            layer.lora_v = Adapter_lora(dim)
            layer.s = s
            bound_method = forward_attn.__get__(layer, layer.__class__)
            setattr(layer, 'forward', bound_method)
        elif len(list(layer.children())) != 0:
            set_lora(layer, dim, s)


######adapter_pafn
def forward_block_pafn(self, x):
    x = torch.cat((x[:, :1, :], x[:, 1:, :] + self.pafn(x[:, 1:, :])), dim=1)
    x = x + self.drop_path(self.attn(self.norm1(x)))
    x = x + self.drop_path(self.mlp(self.norm2(x)))
    return x

class PAFN(nn.Module):
    "Parallel Attention Fusion Network"
    def __init__(self, features, M: int = 1, G: int = 32, d: int = 32, stride: int = 1):
        super().__init__()
        self.M = M
        self.features = features
        # 1.split
        self.convs = nn.ModuleList([])
        for i in range(M):
            self.convs.append(nn.Sequential(
                nn.Conv2d(features, features, kernel_size=3, stride=stride, padding=1+i, dilation=1+i, groups=G, bias=False),
                # nn.BatchNorm2d(features),
                nn.ReLU(inplace=True)
            ))
        # 2.fuse
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(features, d, kernel_size=1, stride=1, bias=False),
                                # nn.BatchNorm2d(d),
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

def set_pafn(model):
    block_num = 0
    # lst = [13, 15, 17, 19, 21, 23]
    lst = [12, 14, 16, 18, 20, 22]
    # lst = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23]
    for layer in model.children():
        if type(layer) == timm.models.vision_transformer.Block:
            if block_num in lst:
                layer.pafn = PAFN(1024)
                bound_method = forward_block_pafn.__get__(layer, layer.__class__)
                setattr(layer, 'forward', bound_method)
            block_num += 1
        elif len(list(layer.children())) != 0:
            set_pafn(layer)

class NewAdapter(torch.nn.Module):
    def __init__(self, model, input_size, num_classes):
        super(NewAdapter, self).__init__()
        self.adapter = model
        self.head = torch.nn.Linear(input_size, num_classes)

    def forward(self, x):
        x_0 = self.adapter(x)
        x_1 = self.head(x_0)
        return x_1

if __name__ == '__main__':
    from thop import profile
    import time  
    
    # 只要下面能导入，这几行就不会报错了
    try:
        from my_adapter_v10 import MyAdapter
    except ImportError:
        pass
        
    inp = torch.randn([1,3,224,224]).cuda()

    model = vit_large_patch16(
        img_size=224,
        num_classes=5,
        drop_path_rate=0.2,
        global_pool=True,
    )
    
    # 您可以在这取消注释，测试一下增加 PEFT 后的 MACs 变化：
    # set_adapter(model)
    # set_lora(model)
    # set_pafn(model)

    model = model.cuda()
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('model number of params (M): %.2f' % (n_parameters / 1.e6))
    torch.cuda.reset_peak_memory_stats()
    memory_before = torch.cuda.memory_allocated()
    # Run model forward
    outputs = model(inp)
    # Get final memory usage
    memory_after = torch.cuda.memory_allocated()
    memory_usage = (memory_after - memory_before) / (1024 ** 2)  # in MB
    
    try:
        from ptflops import get_model_complexity_info
        macs, params = get_model_complexity_info(model, (3, 224, 224), as_strings=False, print_per_layer_stat=False, verbose=False)
        print("ptflops MACs (G):", macs / 1e9)
    except Exception as e:
        print("ptflops err:", e)

    flops, params = profile(model, inputs=(inp,))
    torch.cuda.synchronize()
    start = time.time()
    num_runs = 100
    for _ in range(num_runs):
        inp = torch.randn([1,3,224,224]).cuda()
        outputs = model(inp)
    torch.cuda.synchronize()
    end = time.time()
    infer_time = (end - start) / num_runs
    fps = 1 / infer_time
    print('Params: %.2f M, MAC: %.2f MB, GFLOPS (thop): %.2f, FPS: %.2f, Infer: %.4f s' % (params / 1e6, memory_usage, flops / 1e9, fps, infer_time))
