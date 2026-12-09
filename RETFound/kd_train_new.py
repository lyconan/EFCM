#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import logging
import math
import os
from pathlib import Path

import accelerate
import numpy as np
import torch
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset
from packaging import version
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm
from diffusers.optimization import get_scheduler
from datetime import timedelta
import json
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

import torch.nn.functional as F
import pandas as pd
from my_adapter_v10 import MyAdapter
from Extract_features.resnet_custom import resnet50_baseline
# export HF_HOME=./.cache
import timm


import ssl
ssl._create_default_https_context = ssl._create_unverified_context


logger = get_logger(__name__)

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a ControlNet training script.")
    parser.add_argument(
        "--freeze_model",
        action="store_true",
        default=False,
        help="freeze part of model.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="t2iadapter-model",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=100,
        help=(
            "Save a checkpoint of the training state every X updates. Checkpoints can be used for resuming training via `--resume_from_checkpoint`. "
            "In the case that the checkpoint is better than the final trained model, the checkpoint can also be used for inference."
            "Using a checkpoint for inference requires separate loading of the original pipeline and the individual checkpointed model components."
            "See https://huggingface.co/docs/diffusers/main/en/training/dreambooth#performing-inference-using-a-saved-checkpoint for step by step"
            "instructions."
        ),
    )
    
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-6,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=200, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=16,
        help=("Number of subprocesses to use for data loading."),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    
    parser.add_argument(
        "--set_grads_to_none",
        action="store_true",
        help=(
            "Save more memory by using setting grads to None instead of zero. Be aware, that this changes certain"
            " behaviors, so disable this argument if it causes any problems. More info:"
            " https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html"
        ),
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) to train on (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    )
    parser.add_argument(
        "--target_fea_column", type=str, default="target_fea", help="The column of the dataset containing the target feature."
    )
    parser.add_argument(
        "--source_fea_column",
        type=str,
        default="source_fea",
        help="The column of the dataset containing the adapter conditioning image.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="text",
        help="The column of the dataset containing a caption or a list of captions.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="train_kd",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )
    

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    if args.dataset_name is None and args.train_data_dir is None:
        raise ValueError("Specify either `--dataset_name` or `--train_data_dir`")

    if args.dataset_name is not None and args.train_data_dir is not None:
        raise ValueError("Specify only one of `--dataset_name` or `--train_data_dir`")

    return args


def get_train_dataset(args, accelerator):
    # Get the datasets: you can either provide your own training and evaluation files (see below)
    # or specify a Dataset from the hub (the dataset will be downloaded automatically from the datasets Hub).

    # In distributed training, the load_dataset function guarantees that only one local process can concurrently
    # download the dataset.
    if args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        dataset = load_dataset(
            args.dataset_name,
            args.dataset_config_name,
            cache_dir=args.cache_dir,
        )
    else:
        if args.train_data_dir is not None:
            dataset = load_dataset(
                args.train_data_dir,
                cache_dir=args.cache_dir,
            )
        # See more about loading custom images at
        # https://huggingface.co/docs/datasets/v2.0.0/en/dataset_script

    # Preprocessing the datasets.
    # We need to tokenize inputs and targets.
    column_names = dataset["train"].column_names
    print(dataset)

    # 6. Get the column names for input/target.
    if args.target_fea_column is None:
        target_fea_column = column_names[2]
        logger.info(f"image column defaulting to {target_fea_column}")
    else:
        target_fea_column = args.target_fea_column
        if target_fea_column not in column_names:
            raise ValueError(
                f"`--target_fea_column` value '{args.target_fea_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    if args.caption_column is None:
        caption_column = column_names[0]
        logger.info(f"caption column defaulting to {caption_column}")
    else:
        caption_column = args.caption_column
        if caption_column not in column_names:
            raise ValueError(
                f"`--caption_column` value '{args.caption_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    if args.source_fea_column is None:
        source_fea_column = column_names[2]
        logger.info(f"conditioning image column defaulting to {source_fea_column}")
    else:
        source_fea_column = args.source_fea_column
        if source_fea_column not in column_names:
            raise ValueError(
                f"`--source_fea_column` value '{args.source_fea_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    with accelerator.main_process_first():
        train_dataset = dataset["train"].shuffle(seed=args.seed)
        if args.max_train_samples is not None:
            train_dataset = train_dataset.select(range(args.max_train_samples))
    return train_dataset


def prepare_train_dataset(dataset, accelerator):

    def preprocess_train(examples):

        target_features = [torch.load(t_fea) for t_fea in examples[args.target_fea_column]]
        source_features = []
        mean,std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
        transform = transforms.Compose([
                        transforms.Resize((256,256), interpolation=transforms.InterpolationMode.BICUBIC),
                        # transforms.CenterCrop(256),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=mean, std=std)],
                    )
        for s_path in examples[args.source_fea_column]:
            sample = Image.open(s_path).convert('RGB')
            sample = transform(sample)
            source_features.append(sample)

        examples["image_features"] = target_features
        examples["conditioning_features"] = source_features

        return examples

    with accelerator.main_process_first():
        dataset = dataset.with_transform(preprocess_train)

    return dataset


def collate_fn(examples):
    image_features = torch.stack([example["image_features"] for example in examples])
    image_features = image_features.to(memory_format=torch.contiguous_format).float()

    conditioning_features = torch.stack([example["conditioning_features"] for example in examples])
    conditioning_features = conditioning_features.to(memory_format=torch.contiguous_format).float()

    return {
        "image_features": image_features,
        "conditioning_features": conditioning_features
    }

def fix_random_seeds(seed=42):
    """
    Fix random seeds.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


import random
def make_train_data():  ###生成jsonl文件
    res_path="../data/IDRID/IDRID_enhance_images/train_processed"
    vits_nrp_path="../data/IDRID/IDRID_enhance_features/train_processed"
    file_names = os.listdir(res_path)
    train_f_lst = [os.path.splitext(name)[0] for name in file_names]
    # 从train_f_lst中随机选择一半的数据
    random.shuffle(train_f_lst)
    selected_data = train_f_lst[:len(train_f_lst)]
    print(len(selected_data))
    data = []
    for index, filename in enumerate(selected_data):
        res_pt = os.path.join(res_path, filename + '.png')
        vits_nrp_pt = os.path.join(vits_nrp_path, filename + '.pt')
        if (os.path.isfile(res_pt) and os.path.isfile(vits_nrp_pt)):
            pass
        else:
            print(filename)
            continue
        data.append(
            {"text": "", "source_fea": os.path.join(res_path, filename + '.png'), "target_fea": os.path.join(vits_nrp_path, filename + '.pt')},
        )
    file_path = "data/IDRID_enhance/train_IDRID.jsonl"
    # 逐行写入 JSONL 文件
    with open(file_path, 'w') as file:
        for item in data:
            json.dump(item, file)
            file.write('\n')

class Val_Dataset(torch.utils.data.Dataset):
    def __init__(self):
        res_path="../data/IDRID/IDRID_images/test_processed"
        vits_nrp_path="../data/IDRID/IDRID_features/test_processed"
        # res_path="../data/APTOS/APTOS_images/test_processed"
        # vits_nrp_path="../data/APTOS/APTOS_features/test_processed"
        # res_path="../data/Messidor/Messidor_images/test_processed"
        # vits_nrp_path="../data/Messidor/Messidor_features/test_processed"
        # res_path="../data/PAPILA/PAPILA_images/test_processed"
        # vits_nrp_path="../data/PAPILA/PAPILA_features/test_processed"
        # res_path="../data/Glaucoma/Glaucoma_images/test_processed"
        # vits_nrp_path="../data/Glaucoma/Glaucoma_features/test_processed"
        file_names = os.listdir(res_path)
        train_f_lst = [os.path.splitext(name)[0] for name in file_names]
        val_f_lst = train_f_lst
        tea_data = []
        stu_data = []
        mean,std = IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
        transform = transforms.Compose([
                        transforms.Resize((256,256), interpolation=transforms.InterpolationMode.BICUBIC),
                        # transforms.CenterCrop(256),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=mean, std=std)],
                    )
        for index, filename in enumerate(val_f_lst):
            res_png = os.path.join(res_path, filename + '.png')
            vits_nrp_pt = os.path.join(vits_nrp_path, filename + '.pt')
            if (os.path.isfile(res_png) and os.path.isfile(vits_nrp_pt)):
                res_imgs = Image.open(res_png).convert('RGB')
                res_features = transform(res_imgs)
                res_imgs.close()
                vits_nrp_features = torch.load(vits_nrp_pt)
                stu_data.append(res_features.unsqueeze(0))
                tea_data.append(vits_nrp_features.unsqueeze(0))
        self.stu_out = torch.cat(stu_data, dim=0)
        self.tes_out = torch.cat(tea_data, dim=0)
        self.len = self.tes_out.shape[0]
    def __len__(self):
        return self.len

    def __getitem__(self, index):  # 按照索引读取每个元素的具体内容    
        return self.stu_out[index, :], self.tes_out[index, :]
    
def get_valdata():
    dataset_val = Val_Dataset()
    val_loader = torch.utils.data.DataLoader(dataset_val, batch_size=16, shuffle=False)
    return val_loader

'''
CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes=1 --main_process_port 20688 kd_train_new.py \
 --output_dir="savemodel/savemodel_IDRID_enhance_stkd_v10_mse_kl_TransScan_1" \
 --dataset_name=data/IDRID_enhance \
 --mixed_precision="no" \
 --learning_rate=1e-4 \
 --train_batch_size=64 \
 --gradient_accumulation_steps=4 \
 --report_to="tensorboard" \
 --seed=42 \
 --num_train_epochs=10

CUDA_VISIBLE_DEVICES=1 accelerate launch --num_processes=1 --main_process_port 20688 kd_train_new.py \
 --output_dir="savemodel/savemodel_APTOS_enhance_stkd_v10" \
 --dataset_name=data/APTOS_enhance \
 --mixed_precision="no" \
 --learning_rate=1e-4 \
 --train_batch_size=64 \
 --gradient_accumulation_steps=4 \
 --report_to="tensorboard" \
 --seed=42 \
 --num_train_epochs=10

CUDA_VISIBLE_DEVICES=1 accelerate launch --num_processes=1 --main_process_port 20688 kd_train_new.py \
 --output_dir="savemodel/savemodel_Messidor_enhance_stkd_v10" \
 --dataset_name=data/Messidor_enhance \
 --mixed_precision="no" \
 --learning_rate=1e-4 \
 --train_batch_size=64 \
 --gradient_accumulation_steps=4 \
 --report_to="tensorboard" \
 --seed=42 \
 --num_train_epochs=20

CUDA_VISIBLE_DEVICES=1 accelerate launch --num_processes=1 --main_process_port 20688 kd_train_new.py \
 --output_dir="savemodel/savemodel_PAPILA_enhance_stkd_v10" \
 --dataset_name=data/PAPILA_enhance \
 --mixed_precision="no" \
 --learning_rate=1e-4 \
 --train_batch_size=64 \
 --lr_warmup_steps 200 \
 --gradient_accumulation_steps=4 \
 --report_to="tensorboard" \
 --seed=42 \
 --num_train_epochs=10

CUDA_VISIBLE_DEVICES=1 accelerate launch --num_processes=1 --main_process_port 20688 kd_train_new.py \
 --output_dir="savemodel/savemodel_Glaucoma_enhance_stkd_v10" \
 --dataset_name=data/Glaucoma_enhance \
 --mixed_precision="no" \
 --learning_rate=1e-4 \
 --train_batch_size=64 \
 --lr_warmup_steps 200 \
 --gradient_accumulation_steps=4 \
 --report_to="tensorboard" \
 --seed=42 \
 --num_train_epochs=10
'''

def main(args):

    fix_random_seeds(args.seed)
    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    ipg_handler = InitProcessGroupKwargs(timeout=timedelta(seconds=3600))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[ipg_handler]
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    logger.info("Initializing KD weights.")

    # s_model = resnet50_baseline(pretrained=True)
    # s_model = torch.nn.Sequential(s_model, torch.nn.Linear(1024, 1024))

    # s_model = timm.create_model(
    #     'vit_tiny_patch16_224.augreg_in21k',
    #     pretrained=True,
    #     num_classes=0,  # remove classifier nn.Linear
    # )
    # s_model = torch.nn.Sequential(s_model, torch.nn.Linear(192, 1024))
    # s_model[-1].weight.data.normal_(mean=0.0, std=0.01)
    # s_model[-1].bias.data.zero_()

    s_model = MyAdapter()
    for param in s_model.res.parameters():
        param.requires_grad = False

    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            i = len(weights) - 1

            while len(weights) > 0:
                weights.pop()
                model = models[i]
                torch.save(model.state_dict(), os.path.join(output_dir, 'model_%02d.pth'%i))
                i -= 1

        accelerator.register_save_state_pre_hook(save_model_hook)

    s_model.train()


    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Use 8-bit Adam for lower memory usage or to fine-tune the model in 16GB GPUs
    optimizer_class = torch.optim.AdamW

    # Optimizer creation
    params_to_optimize = s_model.parameters()
    optimizer = optimizer_class(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16

    train_dataset = get_train_dataset(args, accelerator)
    # Then get the training dataset ready to be passed to the dataloader.
    train_dataset = prepare_train_dataset(train_dataset, accelerator)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )

    # Scheduler and math around the number of training steps.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)

    # num_update_steps_per_epoch = math.ceil(1e7 / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )
    print("=========start val_dataloader=========")
    val_dataloader = get_valdata()
    print("=========end val_dataloader=========")
    # Prepare everything with our `accelerator`.
    s_model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        s_model, optimizer, train_dataloader, lr_scheduler
    )

    # # # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    # num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    # # # Afterwards we recalculate our number of training epochs
    # args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)


    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))

        # tensorboard cannot handle list types for config
        accelerator.init_trackers(args.tracker_project_name, config=tracker_config)
    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step = 0
    first_epoch = 0
    initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    image_logs = None
    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(s_model):
                
                teacher_feat = batch["image_features"].to(dtype=weight_dtype)
                
                # Adapter conditioning.
                student_imgs = batch["conditioning_features"].to(dtype=weight_dtype)
                student_feat_refined = s_model(student_imgs)

                kd_loss = F.mse_loss(student_feat_refined.view(student_feat_refined.shape[0], -1), teacher_feat.view(teacher_feat.shape[0], -1))
                original_probs = torch.nn.functional.softmax(teacher_feat.view(teacher_feat.shape[0], -1), dim=1)  # 对原始特征进行 softmax 操作，得到概率分布
                generated_probs = torch.nn.functional.softmax(student_feat_refined.view(student_feat_refined.shape[0], -1), dim=1)  # 对生成特征进行 softmax 操作，得到概率分布
                kl_loss = torch.nn.functional.kl_div(generated_probs.log(), original_probs, reduction='batchmean')
                # loss = kd_loss + kl_loss
                loss = kd_loss + kl_loss
                loss = loss.mean()

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = s_model.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=args.set_grads_to_none)

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if accelerator.is_main_process:
                    if global_step % args.checkpointing_steps == 0:
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

                        val_step = 0
                        val_progress_bar = tqdm(
                            range(0, len(val_dataloader)),
                            initial=initial_global_step,
                            desc="Val",
                            # Only show the progress bar once on each machine.
                            disable=not accelerator.is_local_main_process,
                        )
                        val_kd_mean, val_kl_mean = 0., 0.
                        for val_stu_imgs, val_tea_feas in val_dataloader:
                            with torch.no_grad():
                                val_stu_imgs = val_stu_imgs.to(accelerator.device)
                                val_tea_feas = val_tea_feas.to(accelerator.device)
                                val_stu_feas = s_model(val_stu_imgs)

                                val_kd = F.mse_loss(val_stu_feas.view(val_stu_feas.shape[0], -1), val_tea_feas.view(val_tea_feas.shape[0], -1))
                                #kl_loss
                                val_tea_probs = torch.nn.functional.softmax(val_tea_feas.view(val_tea_feas.shape[0], -1), dim=1)  # 对原始特征进行 softmax 操作，得到概率分布
                                val_stu_probs = torch.nn.functional.softmax(val_stu_feas.view(val_stu_feas.shape[0], -1), dim=1)  # 对生成特征进行 softmax 操作，得到概率分布
                                val_kl = torch.nn.functional.kl_div(val_stu_probs.log(), val_tea_probs, reduction='batchmean')
                                val_kd_mean += val_kd
                                val_kl_mean += val_kl
                                val_progress_bar.update(1)
                                val_step += 1
                                val_logs = {"val_kd_loss": val_kd.detach().item(), "val_kl_loss": val_kl.detach().item()}
                                # val_logs = {"val_kd_loss": val_kd.detach().item()}
                                val_progress_bar.set_postfix(**val_logs)
                                accelerator.log(val_logs, step=val_step)
                        val_progress_bar.close()
                        logger.info("Val mean loss: val_kd_mean {:.4f}, val_kl_mean {:.4f}".format(val_kd_mean/val_step, val_kl_mean/val_step))
                        # logger.info("Val mean loss: val_kl_mean {:.4f}".format(val_kl_mean/val_step))
            
            logs = {"kd_loss": kd_loss.detach().item(), "kl_loss": kl_loss.detach().item(), "loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            # logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                accelerator.save_state(save_path)
                logger.info(f"Saved state to {save_path}")
                break
    progress_bar.close()
    # Create the pipeline using using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
        accelerator.save_state(save_path)
        logger.info(f"Saved state to {save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    
    args = parse_args()
    main(args)


    # make_train_data()





    
