CUDA_VISIBLE_DEVICES=1 python3 train.py --name mrm --stage train --model vit_base_patch16 --model_type ViT-B_16 --num_classes 2 \
    --pretrained_path "../MRM.pth" --dataset_path './DatasetsSplits/RSNA_Pneumonia/' \
    --output_dir "finetuning_outputs_10/" --data_volume '10' --num_steps 10000  --eval_batch_size 512 --img_size 224 \
    --learning_rate 5e-4 --warmup_steps 200 --fp16 --fp16_opt_level O2 --train_batch_size 96
