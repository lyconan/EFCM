import os
import argparse
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import h5py
import setproctitle
from distributed_launch import *
import torch.backends.cudnn as cudnn
import time
import openslide
from torchvision import transforms
from models.model_clam_de_pafn import MyAdapter

setproctitle.setproctitle("extract_features")

def get_args():
    parser = argparse.ArgumentParser('extract features script for whole slide image classification', add_help=False)
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--seed', default=88, type=int)
    parser.add_argument('--device', default='cuda', help='device to use for training / testing')
    parser.add_argument('--input_size', default=256, type=int, help='images input size')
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

class Dataset(torch.utils.data.Dataset):
    def __init__(self):
        # res_path="../T2I-Adapter/data/mydata/res_features_new/h5_files"
        # csv_path = "./splits/NSCLC_subtyping2/splits_0.csv"
        # self.suffix = ".svs"

        res_path="../T2I-Adapter/data/panda_data_256/PANDA_res_features/h5_files"
        csv_path = "./splits/PANDA_subtyping2/splits_0.csv"
        self.suffix = ".tiff"

        df = pd.read_csv(csv_path)
        # val_f_lst = df['slide_id'].dropna().tolist()
        val_f_lst = df['test'].dropna().tolist() + df['val'].dropna().tolist() + df['train'].dropna().tolist()
        stu_data_feas = []
        stu_data_coords = []
        stu_data_imgs_names = []

        for index, filename in tqdm(enumerate(val_f_lst[:]), total=len(val_f_lst)):
            res_h5 = os.path.join(res_path, filename + '.h5')
            if os.path.isfile(res_h5):
                with h5py.File(res_h5, 'r') as res_file:
                    res_features = torch.tensor(res_file['features'][:])
                    res_coords = torch.tensor(res_file['coords'][:])

            source_name = []
            
            for idx, coord in enumerate(res_coords.numpy()):
                source_name.append(filename)

            stu_data_imgs_names += source_name
            stu_data_feas.append(res_features)
            stu_data_coords.append(res_coords)

        self.stu_out_imgs_names = stu_data_imgs_names
        self.stu_out_feas = torch.cat(stu_data_feas, dim=0)
        self.stu_out_coords = torch.cat(stu_data_coords, dim=0)
        self.len = self.stu_out_feas.shape[0]
    def __len__(self):
        return self.len

    def __getitem__(self, index):  # 按照索引读取每个元素的具体内容
        return self.stu_out_feas[index, :], self.stu_out_imgs_names[index], self.stu_out_coords[index]
    

#####CUDA_VISIBLE_DEVICES=1,2 python -m torch.distributed.launch --nproc_per_node=2 --master_port=12358 extract_features_fp_noimg.py
###因为写特征文件的时候是追加，所以写特征文件的时候要先删除原来的h5文件
if __name__ == '__main__':
    args = get_args()
    args.save_feature_path = "output_new_feature/output_panda_FT_depafn_new/h5_files"
    args.save_pt_path = "output_new_feature/output_panda_FT_depafn_new/pt_files"

	
    if not os.path.exists(args.save_feature_path):
        os.makedirs(args.save_feature_path)

    init_distributed_mode(args)     #####分布式初始化进程组
    seed = args.seed + dist.get_rank()
    fix_random_seeds(seed)

    cudnn.benchmark = True 
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()

    dataset= Dataset()

    #####分布式 sampler_train
    sampler_train = torch.utils.data.DistributedSampler(
        dataset, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    print("Sampler_train = %s" % str(sampler_train))
    
    data_loader = torch.utils.data.DataLoader(
            dataset, sampler=sampler_train,
            batch_size=int(args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False)
    
    total_batch_size = args.batch_size * dist.get_world_size()
    num_training_steps_per_epoch = len(dataset) // total_batch_size

    print("Batch size = %d" % total_batch_size)
    print("Number of training examples = %d" % len(dataset))
    print("Number of training steps per epoch = %d" % num_training_steps_per_epoch)

    device = torch.device(args.device)

    # model = resnet50_baseline(pretrained=True)
    # model.to(device)

    s_model = MyAdapter()   ##input_dim=1024, embed_dim=1024
    s_model.load_state_dict(torch.load("results/FT_panda_res50_de_pafn_s1/sflod_0_checkpoint_backbone.pt"))
    s_model.to(device)
    
    torch.distributed.barrier()     #####分布式
    # model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])     #####创建分布式模型
    # model.eval()

    s_model = torch.nn.parallel.DistributedDataParallel(s_model, device_ids=[args.gpu])     #####创建分布式模型
    s_model.eval()


    print(len(data_loader))
    for batch in tqdm(data_loader):
        in_features = batch[0]
        # images = batch[1]
        files_name = batch[1]
        coords = batch[2].detach().numpy()
        # images = images.to(device)
        in_features = in_features.to(device)

        with torch.no_grad():
            # res_out = model(images)
            output = s_model(in_features)
        # output = torch.nn.functional.interpolate(output.view(output.shape[0], 1, -1), size=(768,), mode="linear", align_corners=False).squeeze(1)
        features = output.cpu().detach().numpy()
        
        # print("features.shape:", features.shape)

        for idx in range(0, len(files_name)):
            h5_files_name = os.path.join(args.save_feature_path, files_name[idx]+'.h5')
            asset_dict = {'features': features[idx].reshape(1,-1), 'coords': coords[idx].reshape(1,-1)}
            save_hdf5(h5_files_name, asset_dict, attr_dict= None, mode='a')
    
    torch.distributed.barrier()     #####分布式
    dist.destroy_process_group()    # 撤销进程组，释放资源

    if global_rank == 0:
        root_h5 = args.save_feature_path
        new_save_pt = args.save_pt_path

        if not os.path.exists(new_save_pt):
            os.makedirs(new_save_pt)
        for f_name in os.listdir(root_h5):
            h5path = os.path.join(root_h5, f_name)
            if (os.path.isfile(h5path) and h5path[-3:]== ".h5"):
                with h5py.File(h5path, 'r') as file:
                    features = file['features'][:]
                    coords = file['coords'][:]
                    bag_base, _ = os.path.splitext(f_name)
                    features = torch.from_numpy(features)
                    torch.save(features, os.path.join(new_save_pt, bag_base+'.pt'))
