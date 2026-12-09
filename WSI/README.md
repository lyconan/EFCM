# EFCM — Slide-level Histopathology Experiments (BROW teacher + CLAM)

This part reproduces the whole-slide-image (WSI) experiments of EFCM, built on
[WSI-FT](https://github.com/invoker-LL/WSI-finetuning) (CVPR 2023) and
[CLAM](https://github.com/Mahmoodlab/CLAM). The patch-level teacher is the
[BROW](https://arxiv.org/abs/2309.08259) histopathology foundation model; the compressed student
is a ResNet-50 backbone with the **TransScan** adapter (`models/my_adapter_v10.py`).

Downstream datasets: **NSCLC subtyping**, **BRCA subtyping**, **RCC subtyping**, **Camelyon16**,
**PANDA** (Gleason grading).

## Three Adaptation Strategies (Section of the paper)

| Strategy | Description | Entry scripts |
| --- | --- | --- |
| **Reuse CLAM** | Train a new MIL head on frozen (teacher or distilled) features | `train_stage1.py`, `train.sh`, `train_vib.py` / `vib_train.sh` |
| **Retrain CLAM** | Re-train the feature extractor + MIL head (VIB regularized) | `train_vib.py`, `train_end2end.py` |
| **ETC (End-to-End Training of CLAM)** + EFCM KD | End-to-end fine-tuning of the compressed student distilled from BROW | `train_end2end_kd*.py`, `e2e_train.sh`, `train_stage1_kd*.py` |

## Pipeline

```
0) create_patches.sh        -> cut patches from WSIs (wsi_core/)
1) extract_features_fp.py   -> extract BROW teacher patch features (offline, not included)
2) train_stage1_*.py        -> Stage-1: MIL-head training / KD distillation on patch features
3) extract_topK_ROIs.sh     -> collect top-K attention ROIs for end-to-end tuning
4) train_end2end_*.py       -> Stage-2: end-to-end fine-tuning (ETC; *_kd* = EFCM student)
5) eval.py / eval_kd.py     -> evaluation on the test fold
```

## 0. Environment & Data

```bash
pip install -r requirements.txt
```

- 5-fold train/val/test splits are **not included**; prepare them in CLAM format
  at `splits/<task>/splits_{k}.csv` (e.g. `splits/NSCLC_subtyping2/splits_5.csv`)
- slide-level label lists: create `dataset_csv/<dataset>.csv` (e.g.
  `dataset_csv/camelyon16.csv`) following the CLAM convention
- BROW teacher patch features must be extracted offline into `data_feat/` or
  `features_data/` (h5, one file per slide); `resnet50-19c8e357.pth` is loaded by
  `models/resnet_custom.py`.

## 1. Patch Extraction & Feature Extraction

```bash
bash create_patches.sh      # source slide dir is configured inside the script
bash create_features.sh     # teacher feature extraction (BROW weights required)
```

## 2. Stage-1: MIL Head Training / Distillation

Dataset-specific variants:

```bash
python train_stage1_kd.py --drop_out --early_stopping --weighted_sample \
    --exp_code NSCLC_kd_v10 --task NSCLC_subtyping2 --model_type clam_sb --model_size small \
    --results_dir results/  # see utils/core_utils_kd.py for the KD loss
# variants: train_stage1_brca_kd.py / train_stage1_panda_kd.py /
#           train_stage1_camelyon_kd.py / train_stage1_panda.py ...
```

## 3. Collect Top-K ROIs

```bash
bash extract_topk_rois.sh   # calls extract_topK_ROIs.py
```

## 4. Stage-2: End-to-End Fine-tuning (ETC)

```bash
bash e2e_train.sh           # calls train_end2end_kd*.py (student = my_adapter_v10)
# utils/core_utils_end2end_kd_v10.py implements the end-to-end KD objective
```

## 5. Evaluation

```bash
python eval_kd.py           # per-dataset args; writes eval_results/
```

## Notes

- Upstream code is from
  [WSI-FT](https://github.com/invoker-LL/WSI-finetuning) (CVPR 2023);
  KD / TransScan / end-to-end code (`*_kd*.py`, `models/model_clam_kd.py`,
  `models/my_adapter_v1*.py`) is ours.
- Large artefacts (`data_feat/`, `features_data/`, `savemodel/`, `results/`,
  `eval_results/`) and image data are not included in this repository.
- Please respect the data-release policies of TCGA / PANDA when distributing slide lists.
