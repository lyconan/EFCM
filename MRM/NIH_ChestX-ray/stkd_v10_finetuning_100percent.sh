
CUDA_VISIBLE_DEVICES=1 python3 train_ft_stkd_v10.py --name stkd_v10 --stage train --num_classes 14 \
    --pretrained_path "../savemodel/NIH_ChestX-ray/NIH_ChestX-ray_100_stkd_v10/checkpoint-3510/model_00.pth" \
    --dataset_path '../DatasetsSplits/NIH_ChestX-ray/' \
    --output_dir "stkd_v10_finetuning_outputs_100/" --data_volume '100' --num_steps 100000  --eval_batch_size 512 --img_size 224 \
    --backbone_lr 1e-5 --learning_rate 5e-4 --warmup_steps 5000 --train_batch_size 96 


