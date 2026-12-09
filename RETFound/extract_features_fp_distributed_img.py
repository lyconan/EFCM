import os
import argparse
import torch
import numpy as np
import pandas as pd
from Extract_features.datasets import build_dataset
from tqdm import tqdm
import h5py
import setproctitle
from Extract_features.distributed_launch import *
import torch.backends.cudnn as cudnn
import time
from Extract_features.resnet_custom import resnet50_baseline

from genmodel_vit_large import genmodel_vit_large

setproctitle.setproctitle("extract_features")

def get_args():
    parser = argparse.ArgumentParser('extract features script for whole slide image classification', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--seed', default=88, type=int)
    parser.add_argument('--device', default='cuda', help='device to use for training / testing')
    parser.add_argument('--input_size', default=224, type=int, help='images input size')
    # parser.add_argument('--data_path', default='./data/IDRID/IDRID_enhance_images', type=str, help='dataset path')
    # parser.add_argument('--save_feature_path', default='./data/IDRID/IDRID_enhance_features', type=str, help='save feature path')
    # parser.add_argument('--eval_data_path', default='./data/IDRID/IDRID_enhance_images', type=str, help='dataset path for evaluation')
    # parser.add_argument('--data_path', default='./data/APTOS/APTOS_enhance_images', type=str, help='dataset path')
    # parser.add_argument('--save_feature_path', default='./data/APTOS/APTOS_enhance_features', type=str, help='save feature path')
    # parser.add_argument('--eval_data_path', default='./data/APTOS/APTOS_enhance_images', type=str, help='dataset path for evaluation')
    # parser.add_argument('--data_path', default='./data/Messidor/Messidor_enhance_images', type=str, help='dataset path')
    # parser.add_argument('--save_feature_path', default='./data/Messidor/Messidor_enhance_features', type=str, help='save feature path')
    # parser.add_argument('--eval_data_path', default='./data/Messidor/Messidor_enhance_images', type=str, help='dataset path for evaluation')
    # parser.add_argument('--data_path', default='./data/PAPILA/PAPILA_enhance_images', type=str, help='dataset path')
    # parser.add_argument('--save_feature_path', default='./data/PAPILA/PAPILA_enhance_features', type=str, help='save feature path')
    # parser.add_argument('--eval_data_path', default='./data/PAPILA/PAPILA_enhance_images', type=str, help='dataset path for evaluation')
    parser.add_argument('--data_path', default='./data/Glaucoma/Glaucoma_enhance_images', type=str, help='dataset path')
    parser.add_argument('--save_feature_path', default='./data/Glaucoma/Glaucoma_enhance_features', type=str, help='save feature path')
    parser.add_argument('--eval_data_path', default='./data/Glaucoma/Glaucoma_enhance_images', type=str, help='dataset path for evaluation')
    parser.add_argument('--nb_classes', default=1, type=int, help='number of the classification types')
    parser.add_argument('--num_workers', default=16, type=int)
    parser.add_argument('--pin_mem', action='store_true', default=True, help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')     #env://    tcp://127.0.0.1:50003
    return parser.parse_args()


def save_hdf5(output_path, asset_dict, attr_dict= None, mode='a'):
    
    while True:
        try:
            file = h5py.File(output_path, mode)
            break  # Success!
        except OSError:
            time.sleep(1)  # Wait a bit
    for key, val in asset_dict.items():
        data_shape = val.shape
        if key not in file:
            data_type = val.dtype
            chunk_shape = (1, ) + data_shape[1:]
            maxshape = (None, ) + data_shape[1:]
            dset = file.create_dataset(key, shape=data_shape, maxshape=maxshape, chunks=chunk_shape, dtype=data_type)
            dset[:] = val
            if attr_dict is not None:
                if key in attr_dict.keys():
                    for attr_key, attr_val in attr_dict[key].items():
                        dset.attrs[attr_key] = attr_val
        else:
            dset = file[key]
            dset.resize(len(dset) + data_shape[0], axis=0)
            dset[-data_shape[0]:] = val
    file.close()
    return output_path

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

#####CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=12386 extract_features_fp_distributed_img.py
###因为写特征文件的时候是追加，所以写特征文件的时候要先删除原来的h5文件
if __name__ == '__main__':
    args = get_args()

    init_distributed_mode(args)     #####分布式初始化进程组
    seed = args.seed + dist.get_rank()
    fix_random_seeds(seed)

    cudnn.benchmark = True 
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()

    dataset_train, _ = build_dataset(is_train=True, args=args)
    #####分布式 sampler_train
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    print("Sampler_train = %s" % str(sampler_train))
    
    data_loader = torch.utils.data.DataLoader(
            dataset_train, sampler=sampler_train,
            batch_size=int(args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False)
    
    total_batch_size = args.batch_size * dist.get_world_size()
    num_training_steps_per_epoch = len(dataset_train) // total_batch_size

    print("Batch size = %d" % total_batch_size)
    print("Number of training examples = %d" % len(dataset_train))
    print("Number of training steps per epoch = %d" % num_training_steps_per_epoch)

    device = torch.device(args.device)

    # model = resnet50_baseline(pretrained=True)
    model = genmodel_vit_large(ckpt='pretrain_model/RETFound_cfp_weights.pth')


    model.to(device)
    torch.distributed.barrier()     #####分布式
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])     #####创建分布式模型
    model.eval()
    print(len(data_loader))
    for batch in tqdm(data_loader):
        images = batch[0]
        files_name = batch[2]
        images = images.to(device, non_blocking=True)
        with torch.no_grad():
            output = model(images)
        features = output.cpu().detach()
        
        # print("features.shape:", features.shape)
        for idx in range(0, len(files_name)):
            feature = features[idx].reshape(1,-1)
            
            file_path = os.path.join(args.save_feature_path, files_name[idx][:-4]+'.pt')
            folder_path = os.path.dirname(file_path)
            # 判断文件夹是否存在
            if not os.path.exists(folder_path):
                # 创建文件夹
                os.makedirs(folder_path)
            torch.save(feature, file_path)

    torch.distributed.barrier()     #####分布式
    dist.destroy_process_group()    # 撤销进程组，释放资源
