
CUDA_VISIBLE_DEVICES=1 python3 train_ft_stkd_v10.py --name stkd_v10 --stage train --num_classes 5 \
    --pretrained_path "../savemodel/CheXpert/CheXpert_100_stkd_v10/checkpoint-8730/model_00.pth" \
    --dataset_path '../DatasetsSplits/CheXpert/' \
    --output_dir "stkd_v10_finetuning_outputs_100/" --data_volume '100' --num_steps 200000  --eval_batch_size 512 --img_size 224 \
    --backbone_lr 1e-5 --learning_rate 5e-4 --warmup_steps 15000 --train_batch_size 96