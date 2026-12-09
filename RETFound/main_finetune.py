# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Partly revised by YZ @UCL&Moorfields
# --------------------------------------------------------

import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import timm

# assert timm.__version__ == "0.5.4" # version check
from timm.models.layers import trunc_normal_
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

import util.lr_decay as lrd
import util.misc as misc
from util.datasets import build_dataset
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_vit

from engine_finetune import train_one_epoch, evaluate
import copy
import torch.nn.utils.prune as prune
import torch.quantization

def get_args_parser():
    parser = argparse.ArgumentParser('MAE fine-tuning for image classification', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='vit_large_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')

    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=0.75,
                        help='layer-wise lr decay from ELECTRA/BEiT')

    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=10, metavar='N',
                        help='epochs to warmup LR')

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=None, metavar='PCT',
                        help='Color jitter factor (enabled only when not using Auto/RandAug)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1,
                        help='Label smoothing (default: 0.1)')

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # * Finetuning params
    parser.add_argument('--finetune', default='',type=str,
                        help='finetune from checkpoint')
    parser.add_argument('--task', default='',type=str,
                        help='finetune from checkpoint')
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=True)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool',
                        help='Use class token instead of global pool for classification')

    # Dataset parameters
    parser.add_argument('--data_path', default='/home/jupyter/Mor_DR_data/data/data/IDRID/Disease_Grading/', type=str,
                        help='dataset path')
    parser.add_argument('--nb_classes', default=1000, type=int,
                        help='number of the classification types')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local-rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    return parser

'''
######## For Finetune IDRID#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 5 \
    --data_path ./data/IDRID/IDRID_1/ \
    --task finetune/finetune_IDRiD_100/ \
    --finetune pretrain_model/RETFound_cfp_weights.pth \
    --input_size 224

######## For Evaluation IDRID#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 5 \
    --data_path ./data/IDRID/IDRID_1/ \
    --task internal/internal_IDRiD_100/ \
    --resume finetune/finetune_IDRiD_100/checkpoint-best.pth \
    --input_size 224

######## For Finetune APTOS#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 5 \
    --data_path ./data/APTOS/APTOS_1/ \
    --task finetune/finetune_APTOS_100/ \
    --finetune pretrain_model/RETFound_cfp_weights.pth \
    --input_size 224

######## For Evaluation APTOS#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 5 \
    --data_path ./data/APTOS/APTOS_1/ \
    --task internal/internal_APTOS_100/ \
    --resume finetune/finetune_APTOS_100/checkpoint-best.pth \
    --input_size 224

######## For Finetune Messidor#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 5 \
    --data_path ./data/Messidor/Messidor_1/ \
    --task finetune/finetune_Messidor_100/ \
    --finetune pretrain_model/RETFound_cfp_weights.pth \
    --input_size 224

######## For Evaluation Messidor#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 5 \
    --data_path ./data/Messidor/Messidor_1/ \
    --task internal/internal_Messidor_100/ \
    --resume finetune/finetune_Messidor_100/checkpoint-best.pth \
    --input_size 224

######## For Finetune PAPILA#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48799 main_finetune.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 3 \
    --data_path ./data/PAPILA/PAPILA_1/ \
    --task finetune/finetune_PAPILA_100/ \
    --finetune pretrain_model/RETFound_cfp_weights.pth \
    --input_size 224

######## For Evaluation PAPILA#########
python -m torch.distributed.launch --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 3 \
    --data_path ./data/PAPILA/PAPILA_1/ \
    --task internal/internal_PAPILA_100/ \
    --resume finetune/finetune_PAPILA_100/checkpoint-best.pth \
    --input_size 224

######## For Finetune Glaucoma#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48799 main_finetune.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 3 \
    --data_path ./data/Glaucoma/Glaucoma_1/ \
    --task finetune/finetune_Glaucoma_100/ \
    --finetune pretrain_model/RETFound_cfp_weights.pth \
    --input_size 224

######## For Evaluation Glaucoma#########
python -m torch.distributed.launch --nproc_per_node=1 --master_port=48798 main_finetune.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --blr 5e-3 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.2 \
    --nb_classes 3 \
    --data_path ./data/Glaucoma/Glaucoma_1/ \
    --task internal/internal_Glaucoma_100/ \
    --resume finetune/finetune_Glaucoma_100/checkpoint-best.pth \
    --input_size 224
'''


def main(args):
    # =========================================================================
    # 🔴🔴🔴 论文实验控制开关 (直接在这里修改，分别跑三次获取三行数据) 🔴🔴🔴
    # 可选值: 
    #   'none'         -> 跑 Baseline (原始大模型)
    #   'pruning'      -> 跑 50% 无结构剪枝 (Unstructured Pruning)
    #   'quantization' -> 跑 INT8 动态量化 (INT8 PTQ)
    # =========================================================================
    COMPRESSION_MODE = 'quantization'  # 默认为 none，您也可以在此处直接写死为 'pruning'
    PRUNE_RATIO = 0.5  # 50% 剪枝比例
    # =========================================================================

    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)
    
    # 如果是量化模式，PyTorch原生动态量化仅支持CPU推理
    if COMPRESSION_MODE == 'quantization':
        print("\n⚠️ INT8 PTQ Quantization enabled. Forcing device to CPU for evaluation...\n")
        device = torch.device('cpu')

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    dataset_train = build_dataset(is_train='train', args=args)
    dataset_val = build_dataset(is_train='val', args=args)
    dataset_test = build_dataset(is_train='test', args=args)

    if True:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: ...')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
            
        if args.dist_eval:
            if len(dataset_test) % num_tasks != 0:
                print('Warning: ...')
            sampler_test = torch.utils.data.DistributedSampler(
                dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        else:
            sampler_test = torch.utils.data.SequentialSampler(dataset_test)
            

    if global_rank == 0 and args.log_dir is not None and not args.eval:
        log_dir = args.log_dir+'./'+ args.task.split('/')[-2]
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )
    
    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)
    
    model = models_vit.__dict__[args.model](
        img_size=args.input_size,
        num_classes=args.nb_classes,
        drop_path_rate=args.drop_path,
        global_pool=args.global_pool,
    )

    if args.finetune and getattr(args, 'resume', None) is None:
        checkpoint = torch.load(args.finetune, map_location='cpu')
        print("Load pre-trained checkpoint from: %s" % args.finetune)
        checkpoint_model = checkpoint['model']
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
        interpolate_pos_embed(model, checkpoint_model)
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)
        trunc_normal_(model.head.weight, std=2e-5)

    model.to(device)
    model_without_ddp = model

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256

    # ================= 先建立优化器 =================
    param_groups = lrd.param_groups_lrd(model_without_ddp, args.weight_decay,
        no_weight_decay_list=model_without_ddp.no_weight_decay(),
        layer_decay=args.layer_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler()

    if mixup_fn is not None:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    # ================= 先加载 RESUME 训练好的权重 =================
    # 这一步会把 checkpoint-best.pth 加载到模型中
    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    # 提前记录原始参数量，防止量化后 parameters() 迭代器失效漏算 C++ 打包的权重
    original_n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # =========================================================================
    # --- ADDED: 压缩策略核心实现 (此时权重已加载完毕，执行剪枝/量化才是真实的！) ---
    # =========================================================================
    strategy_str = "None (Baseline)"
    
    if COMPRESSION_MODE == 'pruning':
        import torch.nn.utils.prune as prune_module
        print(f"\n========== Applying Unstructured L1 Pruning ({PRUNE_RATIO*100}%) ==========")
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                prune_module.l1_unstructured(module, name='weight', amount=PRUNE_RATIO)
                prune_module.remove(module, 'weight')
        strategy_str = f"Unstructured ({int(PRUNE_RATIO*100)}%)"

    elif COMPRESSION_MODE == 'quantization':
        import torch.quantization as ptq_module
        print("\n========== Applying INT8 Dynamic Quantization (PTQ) ==========")
        model = ptq_module.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        strategy_str = "INT8 PTQ"
    # =========================================================================

    # =========================================================================
    # --- ADDED: 计算 Params (M) 和 MACs (G) ---
    # =========================================================================
    if COMPRESSION_MODE == 'pruning':
        # 剪枝后获取真实的非零元素个数
        n_parameters = sum(torch.count_nonzero(p).item() for p in model.parameters())
        params_m_str = f"{n_parameters / 1.e6:.2f} (Sparse)"
    elif COMPRESSION_MODE == 'quantization':
        # 量化后，Linear 权重被打包进 C++ 类 _packed_params 中，无法通过 model.parameters() 完整获取。
        # 此时参数量总个数不变，只是从 FP32 变为了 INT8，因此使用 original_n_parameters。
        params_m_str = f"{original_n_parameters / 1.e6:.2f} (INT8)"
    else:
        params_m_str = f"{original_n_parameters / 1.e6:.2f}"
    
    macs_g = 0.0
    if COMPRESSION_MODE == 'quantization':
        # 量化模型使用了特殊的 INT8 算子，第三方库（ptflops/fvcore）会漏算导致得出极小错误值。
        # INT8 量化只是改变了运算精度，实际的乘加次数(MACs)与原模型一致。
        model_name_lower = args.model.lower()
        input_s = args.input_size
        if 'large' in model_name_lower:
            macs_g = 59.67 * ((input_s / 224.0) ** 2)
        elif 'base' in model_name_lower:
            macs_g = 17.58 * ((input_s / 224.0) ** 2)
        elif 'small' in model_name_lower:
            macs_g = 4.60 * ((input_s / 224.0) ** 2)
        elif 'tiny' in model_name_lower:
            macs_g = 1.25 * ((input_s / 224.0) ** 2)
    else:
        try:
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
                try:
                    from ptflops import get_model_complexity_info
                    model_for_macs = copy.deepcopy(model).to(device)
                    model_for_macs.eval()
                    macs, _ = get_model_complexity_info(model_for_macs, (3, args.input_size, args.input_size), 
                                                        as_strings=False, print_per_layer_stat=False, verbose=False)
                    macs_g = macs / 1e9
                except ImportError:
                    try:
                        from fvcore.nn import FlopCountAnalysis
                        model_for_macs = copy.deepcopy(model).to(device)
                        model_for_macs.eval()
                        dummy_input = torch.randn(1, 3, args.input_size, args.input_size).to(device)
                        flops = FlopCountAnalysis(model_for_macs, dummy_input)
                        flops.unsupported_ops_warnings(False)
                        flops.uncalled_modules_warnings(False)
                        macs_g = flops.total() / 1e9
                    except ImportError:
                        from thop import profile
                        model_for_macs = copy.deepcopy(model).to(device)
                        model_for_macs.eval()
                        dummy_input = torch.randn(1, 3, args.input_size, args.input_size).to(device)
                        macs, _ = profile(model_for_macs, inputs=(dummy_input, ), verbose=False)
                        macs_g = macs / 1e9

                del model_for_macs
                if torch.cuda.is_available() and device.type != 'cpu':
                    torch.cuda.empty_cache()
                    
        except Exception as e:
            print(f"WARNING: 动态计算 MACs 失败 ({e})。正在为您应用理论计算值...")
            model_name_lower = args.model.lower()
            input_s = args.input_size
            if 'large' in model_name_lower:
                macs_g = 59.67 * ((input_s / 224.0) ** 2)
            elif 'base' in model_name_lower:
                macs_g = 17.58 * ((input_s / 224.0) ** 2)
            elif 'small' in model_name_lower:
                macs_g = 4.60 * ((input_s / 224.0) ** 2)
            elif 'tiny' in model_name_lower:
                macs_g = 1.25 * ((input_s / 224.0) ** 2)

    if COMPRESSION_MODE == 'pruning':
        macs_g = macs_g * (1.0 - PRUNE_RATIO)
        macs_g_str = f"{macs_g:.2f} (Sparse)"
    elif COMPRESSION_MODE == 'quantization':
        macs_g_str = f"{macs_g:.2f} (INT8)"
    else:
        macs_g_str = f"{macs_g:.2f}"
    # =========================================================================

    # print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %s' % params_m_str)

    # ================= 最后才包装 DDP =================
    if args.distributed and COMPRESSION_MODE != 'quantization':
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    if torch.cuda.is_available() and COMPRESSION_MODE != 'quantization':
        torch.cuda.reset_peak_memory_stats(device)

    # 如果启用了剪枝/量化，通常只进行 Eval 以验证精度下降情况
    if args.eval or COMPRESSION_MODE in ['pruning', 'quantization']:
        test_stats, auc_roc = evaluate(data_loader_test, model, device, args.task, epoch=0, mode='test',num_class=args.nb_classes)
        
        if misc.is_main_process():
            if COMPRESSION_MODE == 'quantization':
                peak_mem_mb_str = "N/A (CPU Eval)"
            else:
                peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if torch.cuda.is_available() else 0.0
                peak_mem_mb_str = f"{peak_mem_mb:.2f}"
            
            acc_val = test_stats.get('acc', test_stats.get('accuracy', test_stats.get('acc1', 0.0)))
            acc_show = acc_val * 100 if acc_val <= 1.0 else acc_val
            auc_show = auc_roc * 100 if auc_roc <= 1.0 else auc_roc

            method_name = "Pruned Model" if COMPRESSION_MODE == 'pruning' else ("Quantized Model" if COMPRESSION_MODE == 'quantization' else "Large Model")

            print("\n" + "="*90)
            print("Table R1 (Generated Row):")
            print("| Method | Compression Strategy | ACC (%) | AUC (%) | Params (M) | Peak Memory (MB) | MACs (G) |")
            print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
            print(f"| {method_name} | {strategy_str} | {acc_show:.2f} | {auc_show:.2f} | {params_m_str} | {peak_mem_mb_str} | {macs_g_str} |")
            print("="*90 + "\n")
            
        if args.eval or COMPRESSION_MODE in ['pruning', 'quantization']:
            exit(0) # 量化、剪枝和评估模式直接退出，不训练

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_auc = 0.0
    final_test_acc = 0.0
    final_test_auc = 0.0

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, mixup_fn, log_writer=log_writer, args=args
        )

        val_stats,val_auc_roc = evaluate(data_loader_val, model, device,args.task,epoch, mode='val',num_class=args.nb_classes)
        if max_auc < val_auc_roc:
            max_auc = val_auc_roc
            if args.output_dir:
                misc.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                    loss_scaler=loss_scaler, epoch=epoch)

        if epoch==(args.epochs-1):
            test_stats,auc_roc = evaluate(data_loader_test, model, device,args.task,epoch, mode='test',num_class=args.nb_classes)
            final_test_acc = test_stats.get('acc', test_stats.get('accuracy', test_stats.get('acc1', 0.0)))
            final_test_auc = auc_roc
        
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        'epoch': epoch, 'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    if misc.is_main_process():
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if torch.cuda.is_available() else 0.0
        acc_show = final_test_acc * 100 if final_test_acc <= 1.0 else final_test_acc
        auc_show = final_test_auc * 100 if final_test_auc <= 1.0 else final_test_auc

        print("\n" + "="*90)
        print("Table R1 (Generated Row):")
        print("| Method | Compression Strategy | ACC (%) | AUC (%) | Params (M) | Peak Memory (MB) | MACs (G) |")
        print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        print(f"| Large Model | None (Baseline) | {acc_show:.2f} | {auc_show:.2f} | {params_m_str} | {peak_mem_mb:.2f} | {macs_g_str} |")
        print("="*90 + "\n")

if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
