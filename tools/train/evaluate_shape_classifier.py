"""
Evaluate trained CLEVR shape classifier on val split.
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
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoImageProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES
from graphspar3d.musep.models.shape_training import (
    ClevrShapeFolderDataset,
    Dinov2ShapeModel,
    _pil_collate,
    confusion_matrix_np,
    precision_recall_from_cm,
)
from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir

logger = logging.getLogger(__name__)


def plot_confusion_matrix(cm: np.ndarray, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLEVR_SHAPES)), CLEVR_SHAPES)
    ax.set_yticks(range(len(CLEVR_SHAPES)), CLEVR_SHAPES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CLEVR shape classifier")
    parser.add_argument("--data_dir", type=Path, default=PROJECT_ROOT / "datasets" / "clevr_shapes")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "shape_classifier_best.pth")
    parser.add_argument("--dinov2_dir", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=Path, default=None, help="Write eval_report.json here")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    dinov2_dir = args.dinov2_dir or resolve_dinov2_dir()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    val_ds = ClevrShapeFolderDataset(args.data_dir.resolve(), "val", augment=False)
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_pil_collate)
    processor = AutoImageProcessor.from_pretrained(str(dinov2_dir), local_files_only=True)

    model, meta = Dinov2ShapeModel.load_head_from_checkpoint(checkpoint, dinov2_dir, device=device)
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="evaluate"):
            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            logits = model(pixel_values)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_true.extend(labels)
            y_pred.extend(preds)

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    cm = confusion_matrix_np(y_true_np, y_pred_np)
    precision, recall, f1 = precision_recall_from_cm(cm)
    accuracy = float((y_true_np == y_pred_np).mean())

    report = {
        "checkpoint": str(checkpoint),
        "data_dir": str(args.data_dir.resolve()),
        "accuracy": round(accuracy, 4),
        "num_samples": int(len(y_true)),
        "per_class": {},
        "confusion_matrix": cm.tolist(),
        "checkpoint_meta": meta,
    }
    for i, shape in enumerate(CLEVR_SHAPES):
        report["per_class"][shape] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(cm[i].sum()),
        }

    out_path = args.output or (checkpoint.parent / "eval_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    cm_png = checkpoint.parent / "eval_confusion_matrix.png"
    plot_confusion_matrix(cm, cm_png, f"Accuracy = {accuracy:.4f}")

    logger.info("Accuracy: %.4f (%d samples)", accuracy, len(y_true))
    for shape in CLEVR_SHAPES:
        pc = report["per_class"][shape]
        logger.info(
            "  %-8s P=%.3f R=%.3f F1=%.3f (n=%d)",
            shape, pc["precision"], pc["recall"], pc["f1"], pc["support"],
        )
    logger.info("Confusion matrix:\n%s", cm)
    logger.info("Report → %s", out_path)


if __name__ == "__main__":
    main()
