
import pdb
import os

# parameter
gpu = "0"
name = "test"
file_path = "stkd_v10_finetuning_outputs_100/stkd_v10_bestauc_checkpoint.bin"
print(os.system('CUDA_VISIBLE_DEVICES=' + gpu +' python3 train_ft_stkd_v10.py --name ' + name + ' --stage test ' + ' --num_classes 14 --pretrained_path ' + file_path +' --eval_batch_size 512 --img_size 224 --dataset_path ./DatasetsSplits/NIH_ChestX-ray/'))

