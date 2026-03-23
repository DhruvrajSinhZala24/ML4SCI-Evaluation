# ML4SCI GSoC 2026 Evaluation Project - DeepLense

This repository contains a complete, reproducible machine learning pipeline designed for the **Google Summer of Code (GSoC) 2026** evaluation under the **Machine Learning for Science (ML4SCI)** organization. It focuses on the **DeepLense** domain: classifying monochromatic astrophysical images as containing a gravitational lens (`lens`) or not (`no_lens`).

## Project Overview

Gravitational lensing is a powerful tool in probing dark matter distribution in the universe. In this project, we build a Convolutional Neural Network (CNN) pipeline to identify strong gravitational lenses from simulated telescope observations.

To facilitate an easy review process and out-of-the-box reproducibility without massive data downloads, this project includes a synthetic dataset generator that simulates realistic morphological properties of lensed and non-lensed sources.

## Repository Structure

```
ML4SCI-Evaluation/
├── README.md                   # Project overview and instructions
├── requirements.txt            # Python dependencies
├── data/                       # Dataset directory (created automatically)
│   └── README.md
├── notebooks/                  # Jupyter notebooks for EDA
│   └── exploration.ipynb
├── src/                        # Source code for the ML pipeline
│   ├── preprocessing.py        # Data synthesis and PyTorch Dataset loading
│   ├── model.py                # CNN Architecture (DeepLenseNet)
│   ├── train.py                # Training loop with validation
│   └── evaluate.py             # Evaluation metrics and plots
├── results/                    # Output logs, metrics, and figures
│   ├── metrics.txt
│   └── plots/
└── report/                     # Final project report
    └── report.md
```

## Setup & Reproducibility

### 1. Environment Setup

It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Running the Pipeline

**Step 2a: Generate Data & Train the Model**
The training script will automatically synthesize the missing dataset before starting the training loop.
```bash
python src/train.py
```

**Step 2b: Evaluate the Model**
After training, evaluate the best model on the test split. The script calculates evaluating Accuracy, Precision, Recall, and F1-Score:
```bash
python src/evaluate.py
```
This will save testing metrics to `results/metrics.txt`, the confusion matrix to `results/plots/confusion_matrix.png`, and the ROC curve to `results/plots/roc_curve.png`.

### 3. Exploratory Data Analysis
To view the dataset and visualize the classes, start Jupyter Notebook:
```bash
jupyter notebook notebooks/exploration.ipynb
```

## Methodology Summary

- **Architecture:** Custom CNN (`DeepLenseNet`) with 3 convolutional blocks, batch normalization, max-pooling, and dropout.
- **Preprocessing:** Normalization and generic random dataset simulation mimicking high-noise astrophysical environments.
- **Metrics:** Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
