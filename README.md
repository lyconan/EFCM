# EFCM: Efficient Fine-tuning on Compressed Models for Deployment of Large Models in Medical Image Analysis

Official PyTorch implementation of the paper:

> **EFCM: Efficient Fine-tuning on Compressed Models for deployment of large models in medical image analysis**
> *Knowledge-Based Systems* (accepted, DOI to be added)

## Overview

<p align="center">
  <img src="assets/framework.png" alt="EFCM framework" width="900"/>
</p>

Large medical foundation models deliver strong performance but are too expensive to deploy in
clinical practice. EFCM is a two-stage framework that makes foundation models deployable:

1. **Stage 1 — Feature Projection Distillation (FPD)**: the features of a frozen foundation model
   (teacher) are distilled into a lightweight compressed model (student, a ResNet-50 backbone
   equipped with the plug-in **TransScan** adapter) using an MSE + KL-divergence objective on
   projected features. The TransScan adapter enlarges the receptive field and compensates for the
   information loss caused by compression.
2. **Stage 2 — Efficient fine-tuning on downstream tasks**: the compressed student is fine-tuned
   on downstream datasets with task-specific heads. For slide-level histopathology, EFCM further
   provides three strategies to adapt the CLAM framework: **Reuse CLAM**, **Retrain CLAM**, and
   **End-to-End Training of CLAM (ETC)**.

EFCM is validated with three foundation models on eleven downstream datasets:

| Foundation model | Modality | Downstream datasets |
| --- | --- | --- |
| [RETFound](https://www.nature.com/articles/s41586-023-06555-1) (ViT-Large) | Retinal colour fundus photography | IDRiD, APTOS, Messidor-2, PAPILA, Glaucoma |
| [MRM](https://openreview.net/forum?id=GOurMySByJx) (ViT-Base) | Chest X-ray | CheXpert, NIH ChestX-ray, RSNA Pneumonia, SIIM-ACR Pneumothorax (segmentation) |
| [BROW](https://arxiv.org/abs/2309.08259) (patch-level) | H&E histopathology (WSI) | NSCLC subtyping, BRCA subtyping, RCC subtyping, Camelyon16, PANDA |

All experiments were run on a single RTX 4090 GPU.

## Repository Layout

```
EFCM/
├── RETFound/   # Retinal fundus experiments (based on RETFound / MAE)
├── MRM/        # Chest X-ray experiments (based on MRM)
├── WSI/        # Slide-level histopathology experiments (based on WSI-FT / CLAM + BROW)
├── LICENSE     # CC BY-NC 4.0
└── README.md
```

Each sub-directory contains its own README with detailed usage instructions.

## Installation

Each sub-project has its own dependency file. Python 3.8 - 3.10 and CUDA 11.x are recommended.

```bash
# RETFound part
conda create -n efcm-retfound python=3.10 -y && conda activate efcm-retfound
pip install -r RETFound/requirement.txt

# MRM part (or use MRM/environment.yaml)
conda create -n efcm-mrm python=3.8 -y && conda activate efcm-mrm
pip install -r MRM/requirements.txt

# WSI part
conda create -n efcm-wsi python=3.8 -y && conda activate efcm-wsi
pip install -r WSI/requirements.txt
```

## Pre-trained Weights & Checkpoints

| File | Description | Source |
| --- | --- | --- |
| `RETFound_cfp_weights.pth` | RETFound ViT-Large teacher, colour fundus photos | [RETFound release](https://github.com/rmaphoh/RETFound_MAE) |
| `MRM.pth` | MRM ViT-Base teacher, chest X-ray | [MRM release](https://github.com/DopamineLcy/MRM) |
| `BROW` model | BROW histopathology teacher (patch-level) | [BROW (arXiv:2309.08259)](https://arxiv.org/abs/2309.08259) |
| `resnet50-19c8e357.pth` | ImageNet ResNet-50 student backbone | torchvision |
| EFCM distilled students / fine-tuned checkpoints | Our released models | [ModelScope](https://www.modelscope.cn/models/ConanLee126/EFCM-checkpoints/files) |

Download the foundation-model teacher weights and place them as follows:

```
EFCM/
├── RETFound/RETFound_cfp_weights.pth
├── MRM/MRM.pth
└── WSI/  (BROW features are extracted offline, see WSI/README.md)
```

## Quick Start

A typical EFCM pipeline (take the RETFound part as an example):

```bash
cd RETFound

# 0) Preprocess & enhance images
python enhance_image.py

# 1) Extract teacher (RETFound) and student (ResNet-50) features
python extract_features_fp_distributed_img.py

# 2) Stage-1: feature projection distillation (FPD) -> TransScan student
python kd_train_new.py \
  --dataset_name ./data/IDRID_enhance \
  --output_dir ./savemodel/savemodel_IDRID_enhance_stkd_v10_mse_kl_TransScan_1 \
  --train_batch_size 64 --num_train_epochs 10 --learning_rate 1e-4

# 3) Stage-2: efficient fine-tuning on the downstream task
python main_finetune_stkd_v10.py \
  --model vit_large_patch16_224 --nb_classes 5 \
  --finetune ./savemodel/savemodel_IDRID_enhance_stkd_v10_mse_kl_TransScan_1/checkpoint-490/model_00.pth \
  --data_path ./data/IDRID/IDRID_enhance_images/ --task IDRiD_enhance_stkd_v10 \
  --output_dir ./finetune/finetune_IDRiD_enhance_stkd_v10_mse_kl_TransScan_1
```

See the README in each sub-directory for the full per-dataset commands, baseline commands
(Full Fine-tuning / Adapter / LoRA / PAFN) and the WSI three-strategy experiments.

## Citation

If you find this code useful for your research, please cite:

```bibtex
@article{li2026efcm,
  title   = {EFCM: Efficient fine-tuning on compressed models for deployment of large models in medical image analysis},
  author  = {Li, Shaojie and Diao, Zhaoshuo and Xiao, Bing},
  journal = {Knowledge-Based Systems},
  year    = {2026},
  note    = {DOI to be added}
}
```

## Acknowledgements

This repository is built upon several excellent open-source projects:

- [RETFound_MAE](https://github.com/rmaphoh/RETFound_MAE) — retinal foundation model (Nature 2023)
- [MRM](https://github.com/DopamineLcy/MRM) — medical image representation learning with masked image modeling (ICLR 2023)
- [WSI-FT](https://github.com/invoker-LL/WSI-finetuning) — task-specific fine-tuning via variational information bottleneck (CVPR 2023)
- [CLAM](https://github.com/Mahmoodlab/CLAM) — data-efficient weakly supervised learning for WSI
- [MAE](https://github.com/facebookresearch/mae) — masked autoencoders
- [T2I-Adapter](https://github.com/TencentARC/T2I-Adapter) — training-scripts reference for feature-level distillation

## Contact

For questions about the code or the paper, please contact Shaojie Li (lyconan126@163.com),
or open a GitHub issue.

## License

This project is released under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license
(the `RETFound/` part is a derivative of RETFound, which is licensed under CC BY-NC 4.0; upstream
components retain their original licenses, see Acknowledgements). It is free for research use;
please contact the authors for commercial use.
