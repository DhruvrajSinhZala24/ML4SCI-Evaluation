# ML4SCI GSoC 2026 Evaluation Report: Gravitational Lens Detection

## Introduction

Strong gravitational lens discovery is a high-value scientific classification problem because lens systems reveal information about dark matter distribution, galaxy evolution, and cosmological structure. This repository targets a DeepLense-style binary task: classify simulated telescope cutouts into `lens` or `no_lens`.

The project was upgraded from a simple proof-of-concept into a more credible experiment pipeline. The branch now emphasizes three engineering goals:

- reproducible experiments,
- non-trivial synthetic data generation,
- richer artifact and metric reporting.

## Methodology

### Synthetic Data

To keep the repository self-contained, the project relies on a configurable synthetic generator rather than external survey downloads. The updated generator creates more realistic morphology by combining:

- foreground elliptical galaxies,
- partial arcs and ring-like structures for the `lens` class,
- asymmetric blobs and distractor crescents for the `no_lens` class,
- background gradients, point sources, and PSF-style blur,
- deterministic generation controlled by a fixed seed.

This produces a better benchmark than the earlier version, which was easy enough to yield perfect metrics with limited scrutiny.

### Model Design

The classifier, `DeepLenseNet`, is a compact convolutional network with:

- stacked convolutional blocks with batch normalization,
- progressive spatial down-sampling,
- adaptive average pooling to reduce dependence on a fixed flattened feature size,
- dropout regularization in the classifier head.

This architecture remains lightweight while being more robust as the image generation process becomes less trivial.

### Training Pipeline

The training workflow now includes:

- command-line configuration for epochs, batch size, learning rate, seed, and dataset size,
- deterministic seeding,
- AdamW optimization,
- validation tracking across epochs,
- checkpoint metadata export,
- learning-curve plotting,
- training summary and history files.

These additions make the experiment easier to reproduce, inspect, and extend.

### Evaluation Pipeline

The evaluation stage now exports more than a confusion matrix. It writes:

- plain-text and JSON metrics,
- a classification report,
- prediction-level CSV outputs,
- ROC and precision-recall curves,
- score-distribution plots,
- specificity and balanced accuracy in addition to accuracy, precision, recall, and F1.

This matters because a model can show excellent ranking quality while still missing too many positive examples at the default threshold.

## Experimental Result

After retraining the upgraded model on the repository dataset and evaluating the saved checkpoint, the current stored metrics are:

- Accuracy: `0.8150`
- Balanced Accuracy: `0.8150`
- Precision: `1.0000`
- Recall: `0.6300`
- Specificity: `1.0000`
- F1-Score: `0.7730`
- ROC-AUC: `0.9826`
- PR-AUC: `0.9835`

These results are more informative than the earlier perfect-score output because they expose the actual operating-point tradeoff: the model is very precise and ranks examples well, but recall can be improved.

## Conclusion

The repository now better reflects the standards expected in scientific machine learning work:

- modular code,
- reproducible experiments,
- configurable synthetic data,
- checkpointed training,
- richer evaluation outputs,
- basic regression tests.

The next logical step is to train longer on regenerated data with `--force-data`, then tune the decision threshold or architecture to close the recall gap while preserving the model's strong discrimination performance.
