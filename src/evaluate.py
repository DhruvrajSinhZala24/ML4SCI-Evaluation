from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

from model import DeepLenseNet
from preprocessing import CLASS_NAMES, generate_synthetic_data, get_dataloaders
from utils import ensure_directory, get_device, load_checkpoint, resolve_repo_path, save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained DeepLense checkpoint.")
    parser.add_argument("--checkpoint", default="results/best_model.pth", help="Path to the saved checkpoint.")
    parser.add_argument("--data-dir", default="data", help="Dataset directory relative to the repository root.")
    parser.add_argument("--results-dir", default="results", help="Directory where evaluation artifacts are written.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size used during evaluation.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=42, help="Seed used for deterministic dataloader ordering.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"), help="Execution device.")
    parser.add_argument(
        "--ensure-data",
        action="store_true",
        help="Generate the synthetic dataset if the configured directory is missing.",
    )
    return parser.parse_args()


def _compute_specificity(confusion: np.ndarray) -> float:
    if confusion.shape != (2, 2):
        return 0.0
    true_negative, false_positive, _, _ = confusion.ravel()
    denominator = true_negative + false_positive
    return float(true_negative / denominator) if denominator else 0.0


def _save_metrics_text(metrics: dict[str, float], output_path: Path) -> None:
    lines = [
        "ML4SCI GSoC 2026 Evaluation Metrics",
        "====================================",
        f"Accuracy          : {metrics['accuracy']:.4f}",
        f"Balanced Accuracy : {metrics['balanced_accuracy']:.4f}",
        f"Precision         : {metrics['precision']:.4f}",
        f"Recall            : {metrics['recall']:.4f}",
        f"Specificity       : {metrics['specificity']:.4f}",
        f"F1-Score          : {metrics['f1_score']:.4f}",
        f"ROC-AUC           : {metrics['roc_auc']:.4f}",
        f"PR-AUC            : {metrics['pr_auc']:.4f}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_model(args: argparse.Namespace) -> dict[str, float]:
    device = get_device(args.device)
    checkpoint_path = resolve_repo_path(args.checkpoint)
    results_dir = ensure_directory(resolve_repo_path(args.results_dir))
    plots_dir = ensure_directory(results_dir / "plots")
    data_dir = resolve_repo_path(args.data_dir)

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    checkpoint_data_config = checkpoint.get("data_config", {})
    checkpoint_model_config = checkpoint.get("model_config", {})
    checkpoint_training_config = checkpoint.get("training_config", {})

    if args.ensure_data and not data_dir.exists():
        generate_synthetic_data(
            base_dir=data_dir,
            num_train=int(checkpoint_data_config.get("num_train", 1000)),
            num_val=int(checkpoint_data_config.get("num_val", 200)),
            num_test=int(checkpoint_data_config.get("num_test", 200)),
            image_size=int(checkpoint_data_config.get("image_size", 64)),
            seed=int(checkpoint_data_config.get("seed", args.seed)),
            force=False,
        )

    _, _, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=args.batch_size or int(checkpoint_training_config.get("batch_size", 32)),
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = DeepLenseNet(dropout=float(checkpoint_model_config.get("dropout", 0.35))).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_labels: list[float] = []
    all_predictions: list[float] = []
    all_probabilities: list[float] = []
    prediction_rows: list[dict[str, object]] = []
    sample_index = 0

    print(f"Evaluating checkpoint {checkpoint_path} on {device}...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(inputs)
            probabilities = torch.sigmoid(logits).squeeze(1)
            predictions = (probabilities >= 0.5).float()

            labels_np = labels.cpu().numpy().flatten()
            predictions_np = predictions.cpu().numpy().flatten()
            probabilities_np = probabilities.cpu().numpy().flatten()

            batch_size = len(labels_np)
            batch_paths = test_loader.dataset.image_paths[sample_index : sample_index + batch_size]
            sample_index += batch_size

            all_labels.extend(labels_np.tolist())
            all_predictions.extend(predictions_np.tolist())
            all_probabilities.extend(probabilities_np.tolist())

            for image_path, label, prediction, probability in zip(
                batch_paths,
                labels_np,
                predictions_np,
                probabilities_np,
            ):
                prediction_rows.append(
                    {
                        "image_path": image_path,
                        "true_label": int(label),
                        "predicted_label": int(prediction),
                        "predicted_probability": float(probability),
                    }
                )

    labels_array = np.asarray(all_labels, dtype=np.float32)
    predictions_array = np.asarray(all_predictions, dtype=np.float32)
    probabilities_array = np.asarray(all_probabilities, dtype=np.float32)

    confusion = confusion_matrix(labels_array, predictions_array)
    false_positive_rate, true_positive_rate, _ = roc_curve(labels_array, probabilities_array)
    precision_curve, recall_curve, _ = precision_recall_curve(labels_array, probabilities_array)

    metrics = {
        "accuracy": float(accuracy_score(labels_array, predictions_array)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_array, predictions_array)),
        "precision": float(precision_score(labels_array, predictions_array, zero_division=0)),
        "recall": float(recall_score(labels_array, predictions_array, zero_division=0)),
        "specificity": _compute_specificity(confusion),
        "f1_score": float(f1_score(labels_array, predictions_array, zero_division=0)),
        "roc_auc": float(auc(false_positive_rate, true_positive_rate)),
        "pr_auc": float(average_precision_score(labels_array, probabilities_array)),
    }

    _save_metrics_text(metrics=metrics, output_path=results_dir / "metrics.txt")
    save_json(results_dir / "metrics.json", metrics)

    report = classification_report(
        labels_array,
        predictions_array,
        target_names=list(CLASS_NAMES),
        zero_division=0,
    )
    (results_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    with (results_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "true_label", "predicted_label", "predicted_probability"],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Lens", "Lens"],
        yticklabels=["No Lens", "Lens"],
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(false_positive_rate, true_positive_rate, linewidth=2, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(plots_dir / "roc_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(recall_curve, precision_curve, linewidth=2, label=f"PR-AUC = {metrics['pr_auc']:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(plots_dir / "precision_recall_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.histplot(probabilities_array[labels_array == 0], color="steelblue", label="No Lens", bins=20, kde=True)
    sns.histplot(probabilities_array[labels_array == 1], color="darkorange", label="Lens", bins=20, kde=True)
    plt.xlabel("Predicted Probability")
    plt.ylabel("Count")
    plt.title("Test-Set Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "score_distribution.png", dpi=300)
    plt.close()

    print((results_dir / "metrics.txt").read_text(encoding="utf-8"))
    print(f"Evaluation complete. Artifacts written to {results_dir}")
    return metrics


if __name__ == "__main__":
    evaluate_model(parse_args())
