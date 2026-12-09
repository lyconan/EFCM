# CUDA_VISIBLE_DEVICES=0 python3 train.py --name mrm --stage train --model vit_base_patch16 --model_type ViT-B_16 --num_classes 2 \
#     --pretrained_path "../MRM.pth" --dataset_path './DatasetsSplits/RSNA_Pneumonia/' \
#     --output_dir "finetuning_outputs_100/" --data_volume '100' --num_steps 50000  --eval_batch_size 512 --img_size 224 \
#     --learning_rate 5e-4 --warmup_steps 2000 --fp16 --fp16_opt_level O2 --train_batch_size 96

CUDA_VISIBLE_DEVICES=1 python3 train_ft.py --name mrm --stage train --model vit_base_patch16 --model_type ViT-B_16 --num_classes 2 \
    --pretrained_path "../MRM.pth" --dataset_path './DatasetsSplits/RSNA_Pneumonia/' \
    --output_dir "finetuning_outputs_100_adapter/" --adapter 'set_adapter' --data_volume '100' --num_steps 15000  --eval_batch_size 512 --img_size 224 \
    --learning_rate 5e-4 --warmup_steps 2000 --fp16 --fp16_opt_level O2 --train_batch_size 96


CUDA_VISIBLE_DEVICES=1 python3 train_ft.py --name mrm --stage train --model vit_base_patch16 --model_type ViT-B_16 --num_classes 2 \
    --pretrained_path "../MRM.pth" --dataset_path './DatasetsSplits/RSNA_Pneumonia/' \
    --output_dir "finetuning_outputs_100_lora/" --adapter 'set_lora' --data_volume '100' --num_steps 15000  --eval_batch_size 512 --img_size 224 \
    --learning_rate 5e-4 --warmup_steps 2000 --fp16 --fp16_opt_level O2 --train_batch_size 96


CUDA_VISIBLE_DEVICES=1 python3 train_ft.py --name mrm --stage train --model vit_base_patch16 --model_type ViT-B_16 --num_classes 2 \
    --pretrained_path "../MRM.pth" --dataset_path './DatasetsSplits/RSNA_Pneumonia/' \
    --output_dir "finetuning_outputs_100_pafn/" --adapter 'set_pafn' --data_volume '100' --num_steps 15000  --eval_batch_size 512 --img_size 224 \
    --learning_rate 5e-4 --warmup_steps 2000 --fp16 --fp16_opt_level O2 --train_batch_size 96