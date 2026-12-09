# EFCM — Chest X-ray Experiments (MRM teacher)

This part reproduces the chest X-ray experiments of EFCM.
The teacher model is [MRM](https://github.com/DopamineLcy/MRM) (ViT-Base, `MRM.pth`,
masked-image-modeling pre-trained on MIMIC-CXR + CheXpert); the compressed student is a
ResNet-50 backbone with the **TransScan** adapter (`my_adapter_v10.py`).

Downstream datasets: **CheXpert** (5-class multi-label), **NIH ChestX-ray14** (14-class
multi-label), **RSNA Pneumonia** (2-class), **SIIM-ACR Pneumothorax** (segmentation, `Siim_Segmentation/`).

## Pipeline

```
Stage-1: kd_train_new.py                    -> distilled TransScan student (checkpoint-*/model_00.pth)
Stage-2: <dataset>/train_ft_stkd_v10.py     -> fine-tuned student (bestauc_checkpoint.bin)
Eval:    <dataset>/test_ft_stkd_v10.py
```

## 0. Environment & Data

```bash
pip install -r requirements.txt
# or
conda env create -f environment.yaml
```

Download `MRM.pth` (MRM ViT-Base pre-trained weights) from the
[MRM release](https://github.com/DopamineLcy/MRM) and place it in this directory.
The `bert/mimic_wordpiece.json` vocabulary is already included.

Dataset split lists (train/val/test image-ID lists) are **not included** in this
repository to keep it lightweight; they use the same format as the official MRM
release. Expected layout (create it with your own split lists):

```
DatasetsSplits/
├── CheXpert/{train_list.txt, val_list.txt, test_list.txt, valid_small_list.txt}
├── NIH_ChestX-ray/{train_list.txt, val_list.txt, test_list.txt, train_1.txt, train_10.txt}
└── RSNA_Pneumonia/{train_list.txt, val_list.txt, test_list.txt}
```

Set the image root of each dataset via the environment variable in
`util/datasets.py` (e.g. `CHEXPERT_PATH`), pointing to your local copy of the images.

## 1. Stage-1: Feature Projection Distillation (FPD)

```bash
python kd_train_new.py --dataset_name ./CheXpert --output_dir ./savemodel/CheXpert/CheXpert_100_stkd_v10 --train_batch_size 96
# analogous for NIH / RSNA (see dataset-level shell scripts)
```

The script extracts MRM teacher features and ResNet-50 student features, builds the
`metadata.jsonl`-style dataset (`make_train_data()`), and trains the TransScan student with
the MSE + KL objective.

## 2. Stage-2: Efficient Fine-tuning

Per-dataset shell scripts contain the exact commands used in the paper:

| Dataset | Baseline (full FT) | Data-volume ablation | EFCM (stkd) | EFCM v10 (TransScan) |
| --- | --- | --- | --- | --- |
| CheXpert | `CheXpert/finetuning_100percent.sh` | `_10percent` / `_1percent` | `stkd_finetuning_100percent.sh` | `stkd_v10_finetuning_100percent.sh` |
| NIH | `NIH_ChestX-ray/finetuning_100percent.sh` | `_10percent` / `_1percent` | `stkd_finetuning_100percent.sh` | `stkd_v10_finetuning_100percent.sh` |
| RSNA | `RSNA/finetuning_100percent.sh` | `_10percent` / `_1percent` | `stkd_finetuning_100percent.sh` | `stkd_v10_finetuning_100percent.sh` |

Example (CheXpert, EFCM):

```bash
python3 train_ft_stkd_v10.py --name stkd_v10 --stage train --num_classes 5 \
    --pretrained_path "../savemodel/CheXpert/CheXpert_100_stkd_v10/checkpoint-8730/model_00.pth" \
    --dataset_path '../DatasetsSplits/CheXpert/' \
    --output_dir "stkd_v10_finetuning_outputs_100/" --data_volume '100' --num_steps 200000 \
    --eval_batch_size 512 --img_size 224 \
    --backbone_lr 1e-5 --learning_rate 5e-4 --warmup_steps 15000 --train_batch_size 96
```

Parameter-efficient baselines (Adapter / LoRA / PAFN) are configured via
`train_ft.py --adapter {set_adapter, set_lora, set_pafn}` (see `RSNA/finetuning_100percent.sh`).

## 3. Evaluation

```bash
python3 test_ft_stkd_v10.py ...   # per-dataset; reports AUC / accuracy
```

Model selection uses the best-validation-AUC checkpoint (`*_bestauc_checkpoint.bin`) written
into the `--output_dir`.

## 4. SIIM-ACR Pneumothorax Segmentation

`Siim_Segmentation/` contains the ViT-UNet segmentation experiments
(configs under `Siim_Segmentation/mmseg/`, launch scripts `ft.sh` / `test.sh` / `tests/`).

## Notes

- Upstream code is from [MRM](https://github.com/DopamineLcy/MRM) (MIT License);
  distillation / TransScan code is ours.
- Training logs, checkpoints and outputs are not included in this repository.
