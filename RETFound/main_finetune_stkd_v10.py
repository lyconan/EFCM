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
import random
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
from my_adapter_v10 import MyAdapter
from Extract_features.resnet_custom import resnet50_baseline

from engine_finetune import train_one_epoch, evaluate
import copy
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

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
    parser.add_argument('--backbone_lr', type=float, default=1e-5, metavar='LR',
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

# 定义一个新的头部
class NewAdapter(torch.nn.Module):
    def __init__(self, model, input_size, num_classes):
        super(NewAdapter, self).__init__()
        self.adapter = model
        self.head = torch.nn.Linear(input_size, num_classes)

    def forward(self, x):
        x_0 = self.adapter(x)
        x_1 = self.head(x_0)
        return x_1

'''
######## For Finetune IDRID#########
CUDA_VISIBLE_DEVICES=2 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48788 main_finetune_stkd_v10.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --backbone_lr 1e-5 \
    --blr 5e-3 \
    --weight_decay 0.05 \
    --nb_classes 5 \
    --data_path ./data/IDRID/IDRID_1/ \
    --task finetune/finetune_IDRiD_enhance_stkd_v10_mse_kl_TransScan_1/ \
    --finetune savemodel/savemodel_IDRID_enhance_stkd_v10_mse_kl_TransScan_1/checkpoint-490/model_00.pth \
    --input_size 256

CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48788 main_finetune_stkd_v10.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --nb_classes 5 \
    --data_path ./data/IDRID/IDRID_1/ \
    --task internal/internal_IDRiD_enhance_stkd_v10_mse_kl_TransScan_1/ \
    --resume finetune/finetune_IDRiD_enhance_stkd_v10_mse_kl_TransScan_1/checkpoint-best.pth \
    --input_size 256

######## For Finetune APTOS#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48785 main_finetune_stkd_v10.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 200 \
    --backbone_lr 1e-6 \
    --blr 5e-3 \
    --weight_decay 0.05 \
    --nb_classes 5 \
    --data_path ./data/APTOS/APTOS_1/ \
    --task finetune/finetune_APTOS_enhance_stkd_v10/ \
    --finetune savemodel/savemodel_APTOS_enhance_stkd_v10/checkpoint-5270/model_00.pth \
    --input_size 256

######## For Evaluation APTOS#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48780 main_finetune_stkd_v10.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --nb_classes 5 \
    --data_path ./data/APTOS/APTOS_1/ \
    --task internal/internal_APTOS_enhance_stkd_v10/ \
    --resume finetune/finetune_APTOS_enhance_stkd_v10/checkpoint-best.pth \
    --input_size 256
    
######## For Finetune Messidor#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48718 main_finetune_stkd_v10.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --backbone_lr 1e-5 \
    --blr 5e-3 \
    --weight_decay 0.05 \
    --nb_classes 5 \
    --data_path ./data/Messidor/Messidor_1/ \
    --task finetune/finetune_Messidor_enhance_stkd_v10/ \
    --finetune savemodel/savemodel_Messidor_enhance_stkd_v10/checkpoint-1430/model_00.pth \
    --input_size 256

######## For Evaluation Messidor#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48728 main_finetune_stkd_v10.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --nb_classes 5 \
    --data_path ./data/Messidor/Messidor_1/ \
    --task internal/internal_Messidor_enhance_stkd_v10/ \
    --resume finetune/finetune_Messidor_enhance_stkd_v10/checkpoint-best.pth \
    --input_size 256

######## For Finetune PAPILA#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48781 main_finetune_stkd_v10.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --backbone_lr 1e-5 \
    --blr 5e-4 \
    --weight_decay 0.005 \
    --nb_classes 3 \
    --data_path ./data/PAPILA/PAPILA_1/ \
    --task finetune/finetune_PAPILA_enhance_stkd_v10/ \
    --finetune savemodel/savemodel_PAPILA_enhance_stkd_v10/checkpoint-920/model_00.pth \
    --input_size 256

######## For Evaluation PAPILA#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48768 main_finetune_stkd_v10.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --nb_classes 3 \
    --data_path ./data/PAPILA/PAPILA_1/ \
    --task internal/internal_PAPILA_enhance_stkd_v10/ \
    --resume finetune/finetune_PAPILA_enhance_stkd_v10/checkpoint-best.pth \
    --input_size 256

######## For Finetune Glaucoma#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48782 main_finetune_stkd_v10.py \
    --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --backbone_lr 1e-5 \
    --blr 5e-4 \
    --weight_decay 0.05 \
    --nb_classes 3 \
    --data_path ./data/Glaucoma/Glaucoma_1/ \
    --task finetune/finetune_Glaucoma_enhance_stkd_v10_2/ \
    --finetune savemodel/savemodel_Glaucoma_enhance_stkd_v10_2/checkpoint-1270/model_00.pth \
    --input_size 256

######## For Evaluation Glaucoma#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48783 main_finetune_stkd_v10.py \
    --eval --batch_size 16 \
    --world_size 1 \
    --model vit_large_patch16 \
    --epochs 100 \
    --nb_classes 3 \
    --data_path ./data/Glaucoma/Glaucoma_1/ \
    --task internal/internal_Glaucoma_enhance_stkd_v10_2/ \
    --resume finetune/finetune_Glaucoma_enhance_stkd_v10_2/checkpoint-best.pth \
    --input_size 256
'''


def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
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
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True)  # shuffle=True to reduce monitor bias
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
            
        if args.dist_eval:
            if len(dataset_test) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_test = torch.utils.data.DistributedSampler(
                dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=True)  # shuffle=True to reduce monitor bias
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
        drop_last=False,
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
    
    model_adapter = MyAdapter()

    if args.finetune and not args.eval:
        checkpoint = torch.load(args.finetune, map_location='cpu')

        print("Load pre-trained checkpoint from: %s" % args.finetune)

        # load pre-trained model
        print('==========================')
        model = NewAdapter(model_adapter, 1024, args.nb_classes)
        model.adapter.load_state_dict(checkpoint, strict=True)
        for param in model.adapter.res.parameters():
            param.requires_grad = False

        model.head.weight.data.normal_(mean=0.0, std=0.01)
        model.head.bias.data.zero_()
        
    if args.eval:
        model = NewAdapter(model_adapter, 1024, args.nb_classes)

    model.to(device)

    model_without_ddp = model
    
    # =========================================================================
    # --- ADDED: 动态计算 Params (M) 和 MACs (G) ---
    # =========================================================================
    n_parameters_total = sum(p.numel() for p in model.parameters())
    params_m_str = f"{n_parameters_total / 1.e6:.2f}"
    
    macs_g = 0.0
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
        print(f"WARNING: 动态计算 MACs 失败 ({e})。请检查第三方算力库是否安装。")
    
    macs_g_str = f"{macs_g:.2f}"
    # =========================================================================

    n_parameters_0 = sum(p.numel() for p in model.parameters())
    print(n_parameters_0)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(n_parameters)
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    optimizer = torch.optim.AdamW([{'params': model_without_ddp.adapter.parameters(),'lr':args.backbone_lr}, {'params': model_without_ddp.head.parameters(),'lr':args.lr}], weight_decay=args.weight_decay)
    loss_scaler = NativeScaler()

    if mixup_fn is not None:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    print("criterion = %s" % str(criterion))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    # =========================================================================
    # --- ADDED: 在测试/训练前重置显存最高点记录 ---
    # =========================================================================
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    if args.eval:
        test_stats, auc_roc = evaluate(data_loader_test, model, device, args.task, epoch=0, mode='test',num_class=args.nb_classes)
        
        # --- ADDED: 打印论文最终行 ---
        if misc.is_main_process():
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if torch.cuda.is_available() else 0.0
            peak_mem_mb_str = f"{peak_mem_mb:.2f}"
            
            acc_val = test_stats.get('acc', test_stats.get('accuracy', test_stats.get('acc1', 0.0)))
            acc_show = acc_val * 100 if acc_val <= 1.0 else acc_val
            auc_show = auc_roc * 100 if auc_roc <= 1.0 else auc_roc

            print("\n" + "="*90)
            print("Table R1 (Generated Row for Distilled Model):")
            print("| Method | Compression Strategy | ACC (%) | AUC (%) | Params (M) | Peak Memory (MB) | MACs (G) |")
            print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
            print(f"| Ours (Distilled Model) | Knowledge Distillation | {acc_show:.2f} | {auc_show:.2f} | {params_m_str} | {peak_mem_mb_str} | {macs_g_str} |")
            print("="*90 + "\n")
        exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0
    max_auc = 0.0
    min_loss = 65535
    
    final_test_acc = 0.0
    final_test_auc = 0.0
    
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, mixup_fn,
            log_writer=log_writer,
            args=args
        )

        val_stats,val_auc_roc = evaluate(data_loader_val, model, device,args.task,epoch, mode='val',num_class=args.nb_classes)
        
        if min_loss>val_stats['loss']:
            min_loss = val_stats['loss']
            print("=======================", epoch)
            if args.output_dir:
                misc.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                    loss_scaler=loss_scaler, epoch=epoch)

        if epoch==(args.epochs-1):
            print("=====Last Epoch=====")
            test_stats,auc_roc = evaluate(data_loader_test, model, device,args.task,epoch, mode='test',num_class=args.nb_classes)
            final_test_acc = test_stats.get('acc', test_stats.get('accuracy', test_stats.get('acc1', 0.0)))
            final_test_auc = auc_roc
            
            to_save = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'scaler': loss_scaler.state_dict(),
                'args': args,
            }
            misc.save_on_master(to_save, args.task+'checkpoint-last.pth')
        
        if log_writer is not None:
            log_writer.add_scalar('perf/val_acc1', val_stats['acc1'], epoch)
            log_writer.add_scalar('perf/val_auc', val_auc_roc, epoch)
            log_writer.add_scalar('perf/val_loss', val_stats['loss'], epoch)
            
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

                
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    # =========================================================================
    # --- ADDED: 训练结束时打印论文最终行 ---
    # =========================================================================
    if misc.is_main_process():
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if torch.cuda.is_available() else 0.0
        peak_mem_mb_str = f"{peak_mem_mb:.2f}"
        
        acc_show = final_test_acc * 100 if final_test_acc <= 1.0 else final_test_acc
        auc_show = final_test_auc * 100 if final_test_auc <= 1.0 else final_test_auc

        print("\n" + "="*90)
        print("Table R1 (Generated Row for Distilled Model):")
        print("| Method | Compression Strategy | ACC (%) | AUC (%) | Params (M) | Peak Memory (MB) | MACs (G) |")
        print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        print(f"| Ours (Distilled Model) | Knowledge Distillation | {acc_show:.2f} | {auc_show:.2f} | {params_m_str} | {peak_mem_mb_str} | {macs_g_str} |")
        print("="*90 + "\n")

if __name__ == '__main__':
    args = get_args_parser()  # 假设这部分在外部定义
    args = args.parse_args()

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)