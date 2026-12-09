# EFCM — Retinal Fundus Experiments (RETFound teacher)

This part reproduces the retinal colour-fundus experiments of EFCM.
The teacher model is [RETFound](https://github.com/rmaphoh/RETFound_MAE) (ViT-Large,
`RETFound_cfp_weights.pth`); the compressed student is a ResNet-50 backbone with the plug-in
**TransScan** adapter ([models/my_adapter_v10.py](my_adapter_v10.py)).

Downstream datasets: **IDRiD** (5-class DR grading), **APTOS** (5-class DR grading),
**Messidor-2** (2-class), **PAPILA** (glaucoma / 2-class), **Glaucoma** (2-class).

## Pipeline

```
raw images --enhance_image.py--> augmented images
          --extract_features_fp_distributed_img.py--> teacher/student features (h5)
          --kd_train_new.py--> Stage-1 FPD distilled TransScan student (checkpoint-xxx/model_00.pth)
          --main_finetune_stkd_v10.py--> Stage-2 fine-tuned student (checkpoint-best.pth)
```

## 0. Environment & Data

```bash
pip install -r requirement.txt
```

Organize each dataset as:

```
data/
├── IDRID/{original_images, IDRID_enhance_images}/
├── APTOS/{original_images, APTOS_enhance_images}/
├── Messidor/{original_images, Messidor_enhance_images}/
├── PAPILA/{original_images, PAPILA_enhance_images}/
└── Glaucoma/{original_images, Glaucoma_enhance_images}/
```

Official train/val/test splits can be generated with `split_data_{aptos,glaucoma,idrid,messidor,papila}.py`.

## 1. Image Enhancement (offline augmentation)

```bash
python enhance_image.py   # adjust in/out dirs inside the script
```

Brightness / contrast / color / sharpness augmentation factors are applied to each image
(`*_enhance_*` variants), following the paper's data-augmentation protocol.

## 2. Feature Extraction (teacher + student)

Requires `RETFound_cfp_weights.pth` (RETFound ViT-Large) and `resnet50-19c8e357.pth` in the
working directory:

```bash
python extract_features_fp_distributed_img.py \
  --data_path      ./data/IDRID/IDRID_enhance_images \
  --eval_data_path ./data/IDRID/IDRID_enhance_images \
  --save_feature_path ./data/IDRID/IDRID_enhance_features
# repeat for APTOS / Messidor / PAPILA / Glaucoma
```

## 3. Stage-1: Feature Projection Distillation (FPD)

`kd_train_new.py` first calls `make_train_data()` to build the `metadata.jsonl` image-folder
dataset (teacher features = `image_features`, student input features = `conditioning_features`),
then trains the TransScan student with an MSE + KL objective:

```bash
python kd_train_new.py \
  --dataset_name ./data/IDRID_enhance \
  --freeze_model false \
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-4 \
  --lr_scheduler cosine --lr_warmup_steps 200 \
  --max_train_steps 490 --num_train_epochs 10 \
  --output_dir ./savemodel/savemodel_IDRID_enhance_stkd_v10_mse_kl_TransScan_1 \
  --report_to tensorboard --seed 42 --train_batch_size 64
```

Ablation variants (in the paper): student = CNN (`..._kl_CNN`), Transformer
(`..._mse_kl_Transformer`), TransScan (`..._mse_kl_TransScan_1`).

## 4. Stage-2: Efficient Fine-tuning on Downstream Tasks

```bash
python main_finetune_stkd_v10.py \
  --model vit_large_patch16_224 --nb_classes 5 \
  --finetune ./savemodel/savemodel_IDRID_enhance_stkd_v10_mse_kl_TransScan_1/checkpoint-490/model_00.pth \
  --data_path ./data/IDRID/IDRID_enhance_images/ \
  --eval_data_path ./data/IDRID/IDRID_enhance_images/ \
  --task IDRiD_enhance_stkd_v10 \
  --output_dir ./finetune/finetune_IDRiD_enhance_stkd_v10_mse_kl_TransScan_1 \
  --batch_size 32 --epoch 100 --lr 5e-4 --layer_decay 0.65 --weight_decay 0.05 \
  --warmup_lr 1e-6 --lr_scale 1 --update_freq 1 --drop_path 0.2 --aa numpy \
  --min_lr 1e-6 --warmup_epochs 5 --start_epoch 0 --salvage_unknown_label 1 \
  --model_ema false --model_ema_decay 0.9999
```

Complete per-dataset commands (IDRiD / APTOS / Messidor / PAPILA / Glaucoma) are collected in
[scripts/finetune_examples.sh](scripts/finetune_examples.sh).

## 5. Baselines

| Method | Script |
| --- | --- |
| Full Fine-tuning | `main_finetune.py` (vanilla) / `main_finetune_new.py` (adds `--backbone_lr`) |
| Adapter | `main_finetune_adapter.py` + `set_adapter.py` |
| LoRA | `main_finetune_lora.py` |
| PAFN | `main_finetune_pafn.py` |
| **EFCM (ours)** | `main_finetune_stkd_v10.py` |

## Key Modules

- `my_adapter_v10.py` — the compressed student: ResNet-50 + TransScan adapter
  (PAFN projection + self-attention + transformer blocks, 1024-d bottleneck).
- `kd_train_new.py` — FPD distillation trainer (MSE + KL) built on the T2I-Adapter training recipe.
- `main_finetune_stkd_v10.py` — stage-2 trainer: loads the distilled student, freezes/distills-keeps
  the teacher branch, and fine-tunes the student head with task labels.

## Notes

- Results (per-epoch logs, `checkpoint-best.pth`, metric summaries) are written to `--output_dir`.
- `Example.ipynb` shows how to organize the data folder for RETFound-style fine-tuning.
- Upstream code is from [RETFound_MAE](https://github.com/rmaphoh/RETFound_MAE) (CC BY-NC 4.0);
  distillation / TransScan code is ours.
