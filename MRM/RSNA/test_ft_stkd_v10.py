import pdb
import os

# parameter
gpu = "2"
name = "test"
file_path = "stkd_v10_finetuning_outputs_100_s_new/stkd_v10_bestauc_checkpoint.bin"
print(os.system('CUDA_VISIBLE_DEVICES=' + gpu +' python3 train_ft_stkd_v10.py --name ' + name + ' --stage test ' + ' --num_classes 2 --pretrained_path ' + file_path +' --eval_batch_size 128 --img_size 384 --dataset_path ./DatasetsSplits/RSNA_Pneumonia/'))



