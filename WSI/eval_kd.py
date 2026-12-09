from __future__ import print_function

import numpy as np

import argparse
import torch
import torch.nn as nn
import pdb
import os
import pandas as pd
from utils.utils import *
from math import floor
import matplotlib.pyplot as plt
from datasets.dataset_generic import Generic_MIL_Dataset, save_splits
import h5py
from utils.eval_utils_kd import *

parser = argparse.ArgumentParser(description='CLAM Evaluation Script')

parser.add_argument('--dataset', type=str, default='', required=True,
                    choices=['BRCA', 'RCC', 'CAM16', 'PANDA', 'NSCLC'], help='dataset select')
parser.add_argument('--data_root_dir', type=str, default='', required=True,
                    help='data directory')
parser.add_argument('--models_exp_code', type=str, default='', required=True,
                    help='experiment code to load trained models (directory under results_dir containing model checkpoints')
parser.add_argument('--save_exp_code', type=str, default='', required=True,
                    help='experiment code to save eval results')
parser.add_argument('--labelcsv_dir', type=str, default='', required=True,
                    help='labelcsv_dir directory, which can be found at ./dataset_csv')
parser.add_argument('--splits_dir', type=str, default='', required=True,
                    help='splits directory, which can be found at ./splits')
parser.add_argument('--k', type=int, default=10, required=True, help='number of folds (default: 10)')



parser.add_argument('--results_dir', type=str, default='./results',
                    help='relative path to results folder, i.e. '+
                    'the directory containing models_exp_code relative to project root (default: ./results)')
parser.add_argument('--model_size', type=str, choices=['small', 'big', 'cl'], default='small', 
                    help='size of model (default: small)')
parser.add_argument('--model_type', type=str, choices=['clam_sb', 'clam_mb', 'mil'], default='clam_sb', 
                    help='type of model (default: clam_sb)')
parser.add_argument('--drop_out', action='store_true', default=True, 
                    help='whether model uses dropout')
parser.add_argument('--k_start', type=int, default=-1, help='start fold (default: -1, last fold)')
parser.add_argument('--k_end', type=int, default=-1, help='end fold (default: -1, first fold)')
parser.add_argument('--fold', type=int, default=-1, help='single fold to evaluate')
parser.add_argument('--micro_average', action='store_true', default=False, 
                    help='use micro_average instead of macro_avearge for multiclass AUC')
parser.add_argument('--split', type=str, choices=['train', 'val', 'test', 'all'], default='test')
parser.add_argument('--task', type=str, default='task_2_tumor_subtyping', choices=['task_1_tumor_vs_normal',  'task_2_tumor_subtyping'])
args = parser.parse_args()

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

# args.save_dir = os.path.join('./eval_results', 'EVAL_' + str(args.save_exp_code))
# args.models_dir = os.path.join(args.results_dir, str(args.models_exp_code))
args.save_dir = os.path.join('./eval_results', str(args.save_exp_code))
args.models_dir = str(args.models_exp_code)

os.makedirs(args.save_dir, exist_ok=True)

if args.splits_dir is None:
    args.splits_dir = args.models_dir

assert os.path.isdir(args.models_dir)
assert os.path.isdir(args.splits_dir)

settings = {'task': args.task,
            'split': args.split,
            'save_dir': args.save_dir, 
            'models_dir': args.models_dir,
            'model_type': args.model_type,
            'drop_out': args.drop_out,
            'model_size': args.model_size}


print(settings)
if args.task == 'task_1_tumor_vs_normal':
    raise NotImplementedError
elif args.task == 'task_2_tumor_subtyping':
    datasetdict = {
        'BRCA':[2, {'IDC':0, 'ILC':1}],
        'RCC':[3, {'CCRCC':0, 'CHRCC':1, 'PRCC':2}],
        'NSCLC':[2, {'LUAD':0, 'LUSC':1}],
        # 'CAM16':[2, {'normal':0, 'tumor':1}],
        'CAM16':[2, {0:0, 1:1}],
        'PANDA':[2, {'grades0':0, 'grades1':1}],
    }
    args.n_classes= datasetdict[args.dataset][0]
    dataset = Generic_MIL_Dataset(csv_path = args.labelcsv_dir,
                            data_dir= args.data_root_dir,
                            shuffle = False, 
                            print_info = True,
                            label_dict = datasetdict[args.dataset][1],
                            patient_strat= False,
                            ignore=[])

else:
    raise NotImplementedError

if args.k_start == -1:
    start = 0
else:
    start = args.k_start
if args.k_end == -1:
    end = args.k
else:
    end = args.k_end

if args.fold == -1:
    folds = range(start, end)
else:
    folds = range(args.fold, args.fold+1)
ckpt_paths = [os.path.join(args.models_dir, 's_{}_checkpoint.pt'.format(fold)) for fold in folds]
datasets_id = {'train': 0, 'val': 1, 'test': 2, 'all': -1}	##s_{}_best_checkpoint.pt

'''
CUDA_VISIBLE_DEVICES=2 python eval_kd.py \
    --dataset NSCLC \
    --data_root_dir ./data/tcga_data_256/vits_nrp_features_new \
    --models_exp_code './results/nsclc_vitnrp_s2021' \
    --save_exp_code 'nsclc_vitnrp_s2021' \
    --labelcsv_dir 'dataset_csv/NSCLC_subtyping2.csv' \
    --splits_dir 'splits/NSCLC_subtyping2' \
    --k 10

CUDA_VISIBLE_DEVICES=1 python eval_kd.py \
    --dataset NSCLC \
    --data_root_dir ./features_data/NSCLC/tcga_FT_stkd_tranfer_from_P \
    --models_exp_code './results/nsclc_FT_stkd_transfer_from_P_s2021' \
    --save_exp_code 'nsclc_FT_stkd_transfer_from_P_s2021' \
    --labelcsv_dir 'dataset_csv/NSCLC_subtyping2.csv' \
    --splits_dir 'splits/NSCLC_subtyping2' \
    --k 10

CUDA_VISIBLE_DEVICES=0 python eval_kd.py \
    --dataset NSCLC \
    --data_root_dir ./features_data/NSCLC/tcga_stkd_v12 \
    --models_exp_code './results/nsclc_vitnrp_s2021' \
    --save_exp_code 'nsclc_reuse_kd_v12' \
    --labelcsv_dir 'dataset_csv/NSCLC_subtyping2.csv' \
    --splits_dir 'splits/NSCLC_subtyping2' \
    --k 10


CUDA_VISIBLE_DEVICES=0 python eval_kd.py \
    --dataset NSCLC \
    --data_root_dir ./data/down_stream_data/TCGA-NSCLC_stkd_v14_feature \
    --models_exp_code './results/nsclc_vitnrp_s2021' \
    --save_exp_code 'tmp_nsclc_reuse_kd_v1*' \
    --labelcsv_dir 'dataset_csv/NSCLC_subtyping2.csv' \
    --splits_dir 'splits/NSCLC_subtyping2' \
    --k 10
'''

'''
python eval_kd.py \
    --dataset PANDA \
    --data_root_dir ./output_new_feature/output_transfer_panda_FT_depafn_new \
    --models_exp_code './results/panda_transfer_FT_depafn_s2021' \
    --save_exp_code 'panda_transfer_FT_depafn' \
    --labelcsv_dir 'dataset_csv/PANDA_subtyping2.csv' \
    --splits_dir 'splits/PANDA_subtyping2' \
    --k 1

CUDA_VISIBLE_DEVICES=1 python eval_kd.py \
    --dataset PANDA \
    --data_root_dir ./features_data/PANDA/panda_stkd_v10_transfer_from_B \
    --models_exp_code './results/panda_stkd_v10_transfer_from_B_s2021' \
    --save_exp_code 'panda_stkd_v10_transfer_from_B_s2021' \
    --labelcsv_dir 'dataset_csv/PANDA_subtyping2.csv' \
    --splits_dir 'splits/PANDA_subtyping2' \
    --k 5
    
CUDA_VISIBLE_DEVICES=0 python eval_kd.py \
    --dataset CAM16 \
    --data_root_dir ./data/down_stream_data/CAMELYON_feature/CAMELYON_stkd_v10 \
    --models_exp_code './results/camelyon_vitnrp_s2021' \
    --save_exp_code 'camelyon_reuse_stkd_v10' \
    --labelcsv_dir 'dataset_csv/camelyon16.csv' \
    --splits_dir 'splits/task_camelyon16' \
    --k 5

CUDA_VISIBLE_DEVICES=0 python eval_kd.py \
    --dataset CAM16 \
    --data_root_dir ./data/down_stream_data/CAMELYON_feature/CAMELYON_FT_stkd_v10_transfer \
    --models_exp_code './results/camelyon_FT_stkd_v10_transfer_s2021' \
    --save_exp_code 'camelyon_FT_stkd_v10_transfer_s2021' \
    --labelcsv_dir 'dataset_csv/camelyon16.csv' \
    --splits_dir 'splits/task_camelyon16' \
    --k 5

CUDA_VISIBLE_DEVICES=0 python eval_kd.py \
    --dataset BRCA \
    --data_root_dir ./data/BRCA_feature/BRCA_vitnrp \
    --models_exp_code './results/brca_vitnrp_s2021' \
    --save_exp_code 'brca_vitnrp_s2021' \
    --labelcsv_dir 'dataset_csv/BRCA_subtyping2.csv' \
    --splits_dir 'splits/BRCA_subtyping2' \
    --k 10

CUDA_VISIBLE_DEVICES=2 python eval_kd.py \
    --dataset BRCA \
    --data_root_dir ./data/BRCA_feature/BRCA_FT_stkd_v10_transfer_from_P_newnew \
    --models_exp_code './results/brca_FT_stkd_v10_transfer_from_P_newnew_s2021' \
    --save_exp_code 'brca_FT_stkd_v10_transfer_from_P_newnew_s2021' \
    --labelcsv_dir 'dataset_csv/BRCA_subtyping2.csv' \
    --splits_dir 'splits/BRCA_subtyping2' \
    --k 10
'''


if __name__ == "__main__":
    all_results = []
    all_auc = []
    all_acc = []

    for ckpt_idx in range(len(ckpt_paths)):
        if datasets_id[args.split] < 0:
            split_dataset = dataset
        else:
            csv_path = '{}/splits_{}.csv'.format(args.splits_dir, folds[ckpt_idx])
            datasets = dataset.return_splits(from_id=False, csv_path=csv_path)
            split_dataset = datasets[datasets_id[args.split]]
        model, patient_results, test_error, auc, df  = eval(split_dataset, args, ckpt_paths[ckpt_idx])
        all_results.append(all_results)
        all_auc.append(auc)
        all_acc.append(1-test_error)
        df.to_csv(os.path.join(args.save_dir, 'fold_{}.csv'.format(folds[ckpt_idx])), index=False)

    final_df = pd.DataFrame({'folds': folds, 'test_auc': all_auc, 'test_acc': all_acc})
    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(folds[0], folds[-1])
    else:
        save_name = 'summary.csv'
    final_df.to_csv(os.path.join(args.save_dir, save_name))
