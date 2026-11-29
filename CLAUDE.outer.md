# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Machine unlearning for label-conditioned Energy-Based Models (EBMs). The goal is to make a pretrained EBM selectively "forget" a class by reshaping its energy landscape — without retraining from scratch.

All code lives in `ebm_unlearning/`. See `ebm_unlearning/CLAUDE.md` for deep internals.

## Setup

```bash
cd ebm_unlearning
pip install -r requirements.txt
```

`protobuf` is pinned to `3.20.3` due to a TensorBoard 2.16 incompatibility.

## Pipeline

All hyperparameters are centralized in `configs/config.yaml` (CIFAR-100 default) or `configs/config_domainnet.yaml`.

**CIFAR / MNIST workflow** — run notebooks in order:
```
notebooks/01_data_setup.ipynb        # download datasets
notebooks/02_ebm_pretraining.ipynb   # train EBM → outputs/checkpoints/ebm_pretrained.pt
notebooks/03_unlearning.ipynb        # unlearn forget class → ebm_unlearned.pt
notebooks/04_evaluation.ipynb        # accuracy + energy gap metrics
notebooks/05_additional_experiments.ipynb
```

**DomainNet workflow:**
```
notebooks/06_domainnet_pretraining.ipynb   # → ebm_pretrained_domainnet.pt
notebooks/07_domainnet_unlearning.ipynb    # → ebm_unlearned_domainnet_*.pt
```

**TensorBoard:**
```bash
tensorboard --logdir outputs/tensorboard
```

## CLI Evaluation Scripts

All scripts run from `ebm_unlearning/`.

**CIFAR-10:**
```bash
python eval_pretrained_ebm.py    --checkpoint outputs/checkpoints/ebm_pretrained.pt    --dataset cifar10 --forget-label 0
python eval_unlearned_ebm.py     --checkpoint outputs/checkpoints/ebm_unlearned.pt     --dataset cifar10 --forget-label 0
python eval_classification_ebm.py --checkpoint outputs/checkpoints/ebm_unlearned.pt   --dataset cifar10 --forget-label 0
```

**CIFAR-100** (needs `--num-classes 100 --backbone resnet18`):
```bash
python eval_classification_ebm.py \
  --checkpoint outputs/checkpoints/ebm_pretrained_cifar100.pt \
  --dataset cifar100 --num-classes 100 --backbone resnet18 --forget-label 11
```

**DomainNet** (10-class subset; tiger is the default forget target).

> **Label indices are alphabetical.** `DomainNetSubset` does `sorted(classes)`, so the
> forget label is the index in the *sorted* class list, not the position in
> `EXPERIMENT_CLASSES`. Tiger = **7** in the 10-class subset and **23** in the 26-class
> subset. Passing `--forget-label 0` targets airplane.

```bash
# All domains
python eval_classification_ebm.py \
  --checkpoint outputs/checkpoints/ebm_pretrained_domainnet.pt \
  --dataset domainnet --num-classes 10 --backbone resnet18 --forget-label 7

# Single domain (real | sketch | clipart | painting)
python eval_classification_ebm.py \
  --checkpoint outputs/checkpoints/ebm_unlearned_domainnet_tiger_sketch.pt \
  --dataset domainnet --domain sketch --num-classes 10 --backbone resnet18 --forget-label 7

# Single class
python eval_classification_ebm.py \
  --checkpoint outputs/checkpoints/ebm_unlearned_domainnet_tiger_sketch.pt \
  --dataset domainnet --filter-class-name tiger --num-classes 10 --backbone resnet18 --forget-label 7
```

## Analysis Tools

```bash
# PCA subspace overlap between forget class and a visually similar retain class (uses CLIP ViT-B/32)
python check_similarity.py

# Prediction distribution across classes before/after unlearning
python check_prediction_distribution.py
```

## Architecture Summary

**Core idea:** `E(x, y)` → scalar; inference = `argmin_y E(x, y)`. Unlearning pushes `E(forget_image, correct_label)` high while anchoring retain-set energies to the pretrained model.

**Model** (`src/models/ebm.py`): `f(x) * e(y)` bilinear interaction, energy head → scalar. Backbones: `conv` (lightweight) or `resnet18` (ImageNet pretrained, partial stage freezing).

**Unlearning losses** (`src/losses/`):

| Loss | Purpose |
|------|---------|
| `forget.py` | Margin contrastive — push forget-set energy up |
| `retain.py` | Normalized MSE vs. frozen pretrained — preserve retain energy |
| `margin.py` | Softplus — enforce `E(retain) > E(forget)` globally |
| `energy_reg.py` | L2 reg — prevent unbounded energy growth |

Combined: `L = λ_f·L_forget + λ_r·L_retain + λ_m·L_margin + λ_e·L_energy`

**DomainNet** (`src/data/domainnet.py`): 10-class subset (`EXPERIMENT_CLASSES`; tiger = index 0). Supports 4 domains (real/sketch/clipart/painting). Domain labels stored for domain-aware splitting; cross-domain generalization is the key research question.

**Chunked label sweep**: `y_chunk` / `neg_chunk` parameters control batch size during the argmin sweep to avoid OOM on large label spaces (important for CIFAR-100 with 100 classes).
