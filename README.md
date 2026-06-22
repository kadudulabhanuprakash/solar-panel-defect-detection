# 🔆 Solar Panel Defect Detection with Deformable DETR

Object detection model for identifying defects in solar panel images, built on **Deformable DETR** (SenseTime) and fine-tuned on the D14 PV Multi-Defect dataset.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)
[![Lightning](https://img.shields.io/badge/Lightning-2.2.5-purple)](https://lightning.ai)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)](https://huggingface.co/SenseTime/deformable-detr)

---

## 📋 Table of Contents
- [Overview](#overview)
- [Results](#results)
- [Dataset](#dataset)
- [Setup](#setup)
- [Training](#training)
- [Inference](#inference)
- [Project Structure](#project-structure)

---

## Overview

This project detects 5 types of solar panel defects from aerial/close-up imagery:

| Class | Label | Notes |
|-------|-------|-------|
| 0 | `black_border` | Dark border artifacts |
| 1 | `broken` | Physically cracked cells |
| 2 | `hot_spot` | Thermal anomaly regions |
| 3 | `no_electricity` | Non-conducting cells |
| 4 | `scratch` | Surface scratches |

**Architecture:** Deformable DETR (ResNet-50 backbone) fine-tuned with:
- Mixed precision training (fp16)
- Cosine annealing with warm restarts (LR scheduler)
- Per-class weighted loss (upweights rare classes `broken`, `no_electricity`)
- Geometric + color augmentations with mandatory brightness correction
- Gradient clipping + gradient accumulation (effective batch = 8)

---

## Results

Evaluated on a 20% held-out validation split (222 images) after **29 epochs**:

| Metric | Value |
|--------|-------|
| mAP @ IoU 0.50 | **14.1%** |
| mAP @ IoU 0.50:0.95 | 9.1% |
| mAP @ IoU 0.75 | 9.6% |
| AR @ maxDets=100 | 9.7% |

> **Note:** These results are from an intermediate checkpoint. The model was still converging — val_loss improved steadily from ~0.957 (epoch 5) to ~0.898 (epoch 14). Training more epochs on higher compute is expected to significantly improve mAP.

**Val loss progression:**

```
Epoch 6  → val_loss: 0.937
Epoch 7  → val_loss: 0.923
Epoch 8  → val_loss: 0.912
Epoch 9  → val_loss: 0.909
Epoch 12 → val_loss: 0.899
Epoch 14 → val_loss: 0.898  ← best checkpoint
```

---

## Dataset

**D14 PV Multi-Defect Dataset** — 1,108 labeled solar panel images in COCO format.

📦 [Download from Kaggle](https://www.kaggle.com/datasets/) ← update with your dataset link

Place it as:
```
datasets/
└── D14_PV_Multi_Defect/
    ├── JPEGImages/          # 1108 .jpg images
    └── Annotations/
        └── coco_annotations_patched.json
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/solar-panel-defect-detection.git
cd solar-panel-defect-detection
```

### 2. Create environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 3. Download checkpoint

The trained checkpoint (~458 MB) is hosted separately due to GitHub file size limits.

**Option A — Kaggle (recommended):**
```bash
# From the Kaggle notebook output:
# /kaggle/working/checkpoints/last.ckpt
# Download via Kaggle UI → Output → Download
```

**Option B — Direct link:** *(add your hosted link here)*

Place it at: `checkpoints/last.ckpt`

---

## Training

### On Kaggle (recommended — free T4 GPU)

1. Upload `notebooks/training_kaggle.ipynb` to Kaggle
2. Add the dataset under **"Add Data"**
3. Enable GPU: **Settings → Accelerator → GPU T4 x2**
4. Run all cells

**Key hyperparameters** (in `Config`):

```python
BATCH_SIZE     = 4          # effective = 8 with grad accumulation
MAX_EPOCHS     = 60
LEARNING_RATE  = 5e-5
LR_BACKBONE    = 5e-6       # 10x lower for backbone
PRECISION      = "16-mixed" # AMP for speed
```

### Locally (GPU required)

```bash
python src/train.py \
    --dataset_root ./datasets/D14_PV_Multi_Defect \
    --checkpoint_dir ./checkpoints \
    --max_epochs 60 \
    --batch_size 4
```

---

## Inference

### Run inference + visualization (VS Code / local)

```bash
python src/inference.py \
    --checkpoint checkpoints/last.ckpt \
    --dataset_root ./datasets/D14_PV_Multi_Defect \
    --score_thresh 0.5 \
    --nms_thresh 0.4
```

This runs on 3 random validation images and shows a side-by-side:
- Ground truth boxes (green)
- Model predictions with scores (red)
- Overlay comparison

### Run full COCO mAP evaluation

```bash
python src/inference.py --checkpoint checkpoints/last.ckpt --full_eval
```

### Adjust confidence threshold

Lower `--score_thresh` to see more detections; raise it for higher precision:
```bash
--score_thresh 0.3   # more detections (higher recall)
--score_thresh 0.7   # fewer, more confident detections
```

---

## Project Structure

```
solar-panel-defect-detection/
│    
│
├── assets/
│   ├── output results
|
│── inference.ipynb
|
|── def-detr-enhanced.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dependencies

See `requirements.txt`. Key packages:

```
torch>=2.0.0
transformers==4.38.2
pytorch-lightning==2.2.5
pycocotools
timm
Pillow
numpy
matplotlib
```

---

## Citation / Acknowledgements

- **Deformable DETR:** [Zhu et al., 2020](https://arxiv.org/abs/2010.04159) — SenseTime/deformable-detr on HuggingFace
- **Dataset:** D14 PV Multi-Defect (COCO-format solar panel defect annotations)
- Training infrastructure: Kaggle free-tier T4 GPU

---

## License

MIT License — see `LICENSE`
