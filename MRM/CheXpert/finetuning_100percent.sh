CUDA_VISIBLE_DEVICES=2 python3 train.py --name mrm --stage train --model vit_base_patch16 --model_type ViT-B_16 --num_classes 5 \
    --pretrained_path "../MRM.pth" --dataset_path './DatasetsSplits/CheXpert/' \
    --output_dir "finetuning_outputs_100/" --data_volume '100' --num_steps 200000  --eval_batch_size 512 --img_size 224 \
    --learning_rate 5e-4 --warmup_steps 15000 --fp16 --fp16_opt_level O2 --train_batch_size 96

