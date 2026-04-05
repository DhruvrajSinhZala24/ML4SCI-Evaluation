# ML4SCI GSoC 2026 Evaluation Project - DeepLense

This repository contains a reproducible machine learning pipeline for the **ML4SCI GSoC 2026** evaluation. The task is binary classification of monochromatic astrophysical images into `lens` and `no_lens`, inspired by the **DeepLense** problem setting.

The project now goes beyond a minimal training script:

- A configurable synthetic data generator creates harder lens and non-lens morphologies.
- Training saves checkpoint metadata, learning curves, and machine-readable experiment history.
- Evaluation exports richer metrics, prediction-level outputs, and additional plots.
- Small regression tests cover dataset generation and checkpoint loading.

## Project Overview

Strong gravitational lenses are rare and scientifically valuable. This repository demonstrates how to package a full image-classification workflow around that problem: synthetic data creation, data loading, CNN training, model checkpointing, and quantitative evaluation.

The included dataset generator avoids large external downloads while still creating realistic structure: foreground galaxies, asymmetric blobs, partial arcs, background gradients, and faint point sources. That makes the benchmark more useful than a trivially separable toy set.

## Repository Structure

```text
ML4SCI-Evaluation/
├── README.md
├── requirements.txt
├── data/                       # Default synthetic dataset location
├── notebooks/
│   └── exploration.ipynb
├── report/
│   └── report.md
├── results/                    # Checkpoints, metrics, plots, and predictions
├── src/
│   ├── evaluate.py             # Evaluation CLI and reporting
│   ├── model.py                # DeepLenseNet architecture
│   ├── preprocessing.py        # Synthetic data generation and dataloaders
│   ├── train.py                # Training CLI with checkpoint/history export
│   └── utils.py                # Reproducibility and checkpoint helpers
└── tests/
    └── test_pipeline.py
```

## Setup

Use a virtual environment and install the dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running The Pipeline

### 1. Train

The default command reuses the repository dataset when it already exists and writes artifacts under `results/`.

```bash
python src/train.py
```

Useful flags:

```bash
python src/train.py \
  --epochs 20 \
  --batch-size 32 \
  --learning-rate 1e-3 \
  --seed 42 \
  --force-data
```

Key training outputs:

- `results/best_model.pth`
- `results/training_history.json`
- `results/training_summary.json`
- `results/training_summary.txt`
- `results/plots/training_curves.png`

### 2. Evaluate

After training, evaluate the best checkpoint:

```bash
python src/evaluate.py
```

Evaluation outputs include:

- `results/metrics.txt`
- `results/metrics.json`
- `results/classification_report.txt`
- `results/test_predictions.csv`
- `results/plots/confusion_matrix.png`
- `results/plots/roc_curve.png`
- `results/plots/precision_recall_curve.png`
- `results/plots/score_distribution.png`

### 3. Run Tests

```bash
python -m unittest discover -s tests
```

## Current Verified Baseline

Using the upgraded pipeline on the repository dataset with a short CPU training run, the stored evaluation artifacts report:

- Accuracy: `0.8150`
- Balanced Accuracy: `0.8150`
- Precision: `1.0000`
- Recall: `0.6300`
- F1-Score: `0.7730`
- ROC-AUC: `0.9826`
- PR-AUC: `0.9835`

These metrics are more informative than the original all-ones baseline because the new reporting surfaces both ranking quality and the current recall gap.

## Methodology Summary

- **Architecture:** `DeepLenseNet`, a CNN with batch normalization, progressive feature extraction, adaptive average pooling, and dropout.
- **Synthetic Data:** Configurable generator with foreground galaxies, partial arcs, asymmetric distractors, PSF-style blur, gradients, and point-source clutter.
- **Training:** Deterministic seeding, AdamW optimization, checkpoint metadata, validation tracking, early stopping, and learning-curve export.
- **Evaluation:** Accuracy, balanced accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, classification report, and prediction-level CSV export.

## Next Directions

- Train longer on regenerated data with `--force-data` to benchmark the harder synthetic distribution.
- Sweep hyperparameters or add threshold tuning to improve recall without sacrificing precision.
- Replace the synthetic generator with real DeepLense data loaders when external data access is allowed.
