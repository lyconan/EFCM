CUDA_VISIBLE_DEVICES=2 python3 train_ft_stkd_v10.py --name stkd_v10 --stage train --num_classes 2 \
    --pretrained_path "../savemodel/RSNA/RSNA_100_stkd_v10_new/checkpoint-1050/model_00.pth" \
    --dataset_path '../DatasetsSplits/RSNA_Pneumonia/' \
    --output_dir "stkd_v10_finetuning_outputs_100_s_new/" --data_volume '100' --num_steps 20000  --eval_batch_size 512 --img_size 224 \
    --backbone_lr 1e-5 --learning_rate 5e-3 --warmup_steps 2000 --train_batch_size 96

