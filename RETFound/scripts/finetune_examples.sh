CUDA_VISIBLE_DEVICES=2 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48788 main_finetune_stkd_v10.py \
--batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--epochs 100 \
--backbone_lr 1e-5 \
--blr 5e-3 \
--weight_decay 0.05 \
--nb_classes 5 \
--data_path ./data/IDRID/IDRID_1/ \
--task finetune/finetune_IDRiD_enhance_stkd_v10_mse_kl_TransScan_1/ \
--finetune savemodel/savemodel_IDRID_enhance_stkd_v10_mse_kl_TransScan_1/checkpoint-490/model_00.pth \
--input_size 256
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48788 main_finetune_stkd_v10.py \
--eval --batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--nb_classes 5 \
--data_path ./data/IDRID/IDRID_1/ \
--task internal/internal_IDRiD_enhance_stkd_v10_mse_kl_TransScan_1/ \
--resume finetune/finetune_IDRiD_enhance_stkd_v10_mse_kl_TransScan_1/checkpoint-best.pth \
--input_size 256
For Finetune APTOS#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48785 main_finetune_stkd_v10.py \
--batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--epochs 200 \
--backbone_lr 1e-6 \
--blr 5e-3 \
--weight_decay 0.05 \
--nb_classes 5 \
--data_path ./data/APTOS/APTOS_1/ \
--task finetune/finetune_APTOS_enhance_stkd_v10/ \
--finetune savemodel/savemodel_APTOS_enhance_stkd_v10/checkpoint-5270/model_00.pth \
--input_size 256
For Evaluation APTOS#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48780 main_finetune_stkd_v10.py \
--eval --batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--nb_classes 5 \
--data_path ./data/APTOS/APTOS_1/ \
--task internal/internal_APTOS_enhance_stkd_v10/ \
--resume finetune/finetune_APTOS_enhance_stkd_v10/checkpoint-best.pth \
--input_size 256
For Finetune Messidor#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48718 main_finetune_stkd_v10.py \
--batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--epochs 100 \
--backbone_lr 1e-5 \
--blr 5e-3 \
--weight_decay 0.05 \
--nb_classes 5 \
--data_path ./data/Messidor/Messidor_1/ \
--task finetune/finetune_Messidor_enhance_stkd_v10/ \
--finetune savemodel/savemodel_Messidor_enhance_stkd_v10/checkpoint-1430/model_00.pth \
--input_size 256
For Evaluation Messidor#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48728 main_finetune_stkd_v10.py \
--eval --batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--epochs 100 \
--nb_classes 5 \
--data_path ./data/Messidor/Messidor_1/ \
--task internal/internal_Messidor_enhance_stkd_v10/ \
--resume finetune/finetune_Messidor_enhance_stkd_v10/checkpoint-best.pth \
--input_size 256
For Finetune PAPILA#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48781 main_finetune_stkd_v10.py \
--batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--epochs 100 \
--backbone_lr 1e-5 \
--blr 5e-4 \
--weight_decay 0.005 \
--nb_classes 3 \
--data_path ./data/PAPILA/PAPILA_1/ \
--task finetune/finetune_PAPILA_enhance_stkd_v10/ \
--finetune savemodel/savemodel_PAPILA_enhance_stkd_v10/checkpoint-920/model_00.pth \
--input_size 256
For Evaluation PAPILA#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48768 main_finetune_stkd_v10.py \
--eval --batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--epochs 100 \
--nb_classes 3 \
--data_path ./data/PAPILA/PAPILA_1/ \
--task internal/internal_PAPILA_enhance_stkd_v10/ \
--resume finetune/finetune_PAPILA_enhance_stkd_v10/checkpoint-best.pth \
--input_size 256
For Finetune Glaucoma#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48782 main_finetune_stkd_v10.py \
--batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--epochs 100 \
--backbone_lr 1e-5 \
--blr 5e-4 \
--weight_decay 0.05 \
--nb_classes 3 \
--data_path ./data/Glaucoma/Glaucoma_1/ \
--task finetune/finetune_Glaucoma_enhance_stkd_v10_2/ \
--finetune savemodel/savemodel_Glaucoma_enhance_stkd_v10_2/checkpoint-1270/model_00.pth \
--input_size 256
For Evaluation Glaucoma#########
CUDA_VISIBLE_DEVICES=1 python -m torch.distributed.launch --nproc_per_node=1 --master_port=48783 main_finetune_stkd_v10.py \
--eval --batch_size 16 \
--world_size 1 \
--model vit_large_patch16 \
--epochs 100 \
--nb_classes 3 \
--data_path ./data/Glaucoma/Glaucoma_1/ \
--task internal/internal_Glaucoma_enhance_stkd_v10_2/ \
--resume finetune/finetune_Glaucoma_enhance_stkd_v10_2/checkpoint-best.pth \
--input_size 256
# === 
