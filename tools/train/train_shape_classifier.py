"""
Train DINOv2 ViT-B/14 linear head on CLEVR shape crops.

Saves best checkpoint to ``checkpoints/shape_classifier_best.pth``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoImageProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES
from graphspar3d.musep.models.shape_training import (
    Dinov2ShapeModel,
    confusion_matrix_np,
    make_dataloaders,
)
from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate(
    model: Dinov2ShapeModel,
    loader: DataLoader,
    processor,
    device: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="val", leave=False):
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        labels_t = torch.tensor(labels, device=device)
        logits = model(pixel_values)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels_t).sum().item())
        total += len(labels)
        y_true.extend(labels)
        y_pred.extend(preds.cpu().tolist())

    acc = correct / max(total, 1)
    return acc, np.array(y_true), np.array(y_pred)


def plot_training_curves(history: dict, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="train_loss")
    ax.plot(epochs, history["val_accuracy"], label="val_accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.set_title("Shape Classifier Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = output_dir / "training_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Training curves → %s", path)


def plot_confusion_matrix(cm: np.ndarray, output_dir: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLEVR_SHAPES)), CLEVR_SHAPES)
    ax.set_yticks(range(len(CLEVR_SHAPES)), CLEVR_SHAPES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix → %s", path)


def train_one_epoch(
    model: Dinov2ShapeModel,
    loader: DataLoader,
    processor,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: str,
) -> float:
    model.train()
    model.freeze_backbone()
    total_loss = 0.0
    n_batches = 0

    for images, labels in tqdm(loader, desc="train", leave=False):
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        labels_t = torch.tensor(labels, dtype=torch.long, device=device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(pixel_values)
        loss = loss_fn(logits, labels_t)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CLEVR DINOv2 shape classifier")
    parser.add_argument("--data_dir", type=Path, default=PROJECT_ROOT / "datasets" / "clevr_shapes")
    parser.add_argument("--dinov2_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA unavailable — using CPU")
        device = "cpu"

    dinov2_dir = args.dinov2_dir or resolve_dinov2_dir()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "shape_classifier_best.pth"

    train_loader, val_loader = make_dataloaders(
        data_dir, batch_size=args.batch_size, num_workers=args.num_workers
    )
    processor = AutoImageProcessor.from_pretrained(str(dinov2_dir), local_files_only=True)

    model = Dinov2ShapeModel(dinov2_dir, device=device)
    model.freeze_backbone()
    model.to(device)

    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_accuracy": []}
    best_acc = -1.0
    best_cm = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, processor, optimizer, loss_fn, device)
        val_acc, y_true, y_pred = evaluate(model, val_loader, processor, device)
        history["train_loss"].append(train_loss)
        history["val_accuracy"].append(val_acc)
        logger.info("Epoch %d/%d — train_loss=%.4f val_acc=%.4f", epoch, args.epochs, train_loss, val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_cm = confusion_matrix_np(y_true, y_pred)
            model.save_checkpoint(
                best_path,
                val_accuracy=val_acc,
                epoch=epoch,
                extra={"train_loss": train_loss},
            )

    plot_training_curves(history, output_dir)
    if best_cm is not None:
        plot_confusion_matrix(best_cm, output_dir, f"Best Val Acc = {best_acc:.4f}")

    history_path = output_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    logger.info("Best checkpoint: %s (val_acc=%.4f)", best_path, best_acc)


if __name__ == "__main__":
    main()
