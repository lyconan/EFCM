CUDA_VISIBLE_DEVICES=0 python3 train.py --name mrm --stage train --model vit_base_patch16 --model_type ViT-B_16 --num_classes 5 \
    --pretrained_path "../MRM.pth" --dataset_path './DatasetsSplits/CheXpert/' \
    --output_dir "finetuning_outputs_1/" --data_volume '1' --num_steps 2000  --eval_batch_size 512 --img_size 224 \
    --learning_rate 3e-3 --warmup_steps 150 --fp16 --fp16_opt_level O2 --train_batch_size 96
