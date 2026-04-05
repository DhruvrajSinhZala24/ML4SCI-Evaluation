from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn
import torch.optim as optim

from model import DeepLenseNet
from preprocessing import CLASS_NAMES, generate_synthetic_data, get_dataloaders
from utils import ensure_directory, get_device, resolve_repo_path, save_json, seed_everything

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the DeepLense gravitational-lens classifier.")
    parser.add_argument("--data-dir", default="data", help="Dataset directory relative to the repository root.")
    parser.add_argument("--results-dir", default="results", help="Artifact directory relative to the repository root.")
    parser.add_argument("--epochs", type=int, default=15, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--dropout", type=float, default=0.35, help="Classifier dropout.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used across numpy and torch.")
    parser.add_argument("--image-size", type=int, default=64, help="Synthetic image width and height.")
    parser.add_argument("--num-train", type=int, default=1000, help="Number of training samples.")
    parser.add_argument("--num-val", type=int, default=200, help="Number of validation samples.")
    parser.add_argument("--num-test", type=int, default=200, help="Number of held-out test samples.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"), help="Execution device.")
    parser.add_argument("--force-data", action="store_true", help="Regenerate the synthetic dataset before training.")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=4,
        help="Stop when validation loss does not improve for this many epochs.",
    )
    return parser.parse_args()


def _run_epoch(
    model: DeepLenseNet,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(mode=is_training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.set_grad_enabled(is_training):
        for inputs, labels in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).float()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (predictions == labels).sum().item()
            total_examples += batch_size

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
    }


def _save_training_curves(history: list[dict[str, float]], output_path: Path) -> None:
    epochs = [entry["epoch"] for entry in history]
    train_losses = [entry["train_loss"] for entry in history]
    val_losses = [entry["val_loss"] for entry in history]
    train_accuracies = [entry["train_accuracy"] for entry in history]
    val_accuracies = [entry["val_accuracy"] for entry in history]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Train Loss", linewidth=2)
    plt.plot(epochs, val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, label="Train Accuracy", linewidth=2)
    plt.plot(epochs, val_accuracies, label="Val Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def train_model(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    device = get_device(args.device)
    print(f"Using device: {device}")

    data_dir = resolve_repo_path(args.data_dir)
    results_dir = ensure_directory(resolve_repo_path(args.results_dir))
    plots_dir = ensure_directory(results_dir / "plots")

    generate_synthetic_data(
        base_dir=data_dir,
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        image_size=args.image_size,
        seed=args.seed,
        force=args.force_data,
    )

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = DeepLenseNet(dropout=args.dropout).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    best_model_path = results_dir / "best_model.pth"
    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    training_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "device": str(device),
    }
    data_config = {
        "data_dir": str(data_dir),
        "image_size": args.image_size,
        "num_train": args.num_train,
        "num_val": args.num_val,
        "num_test": args.num_test,
        "seed": args.seed,
    }
    model_config = {
        "dropout": args.dropout,
        "class_names": list(CLASS_NAMES),
    }

    print("Beginning training loop...")
    for epoch in range(1, args.epochs + 1):
        train_metrics = _run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_metrics = _run_epoch(model, val_loader, criterion, device)

        scheduler.step(val_metrics["loss"])

        learning_rate = optimizer.param_groups[0]["lr"]
        history_entry = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": learning_rate,
        }
        history.append(history_entry)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
            f"LR: {learning_rate:.6f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "training_config": training_config,
                "data_config": data_config,
                "model_config": model_config,
            }
            torch.save(checkpoint, best_model_path)
            print(f"  [*] Saved new best checkpoint to {best_model_path}")
        else:
            epochs_without_improvement += 1

        if args.early_stopping_patience >= 0 and epochs_without_improvement > args.early_stopping_patience:
            print("Early stopping triggered.")
            break

    _save_training_curves(history=history, output_path=plots_dir / "training_curves.png")
    save_json(results_dir / "training_history.json", {"history": history})

    training_summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_ran": len(history),
        "training_config": training_config,
        "data_config": data_config,
        "model_config": model_config,
    }
    save_json(results_dir / "training_summary.json", training_summary)

    summary_lines = [
        "ML4SCI GSoC 2026 Training Summary",
        "=================================",
        f"Best epoch       : {best_epoch}",
        f"Best val loss    : {best_val_loss:.4f}",
        f"Epochs completed : {len(history)}",
        f"Checkpoint path  : {best_model_path}",
    ]
    (results_dir / "training_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"Training complete. Best validation loss: {best_val_loss:.4f}")
    return best_model_path


if __name__ == "__main__":
    train_model(parse_args())
