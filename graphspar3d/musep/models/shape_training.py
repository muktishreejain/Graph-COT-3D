"""
Shared utilities for CLEVR shape classifier training and evaluation.

Backbone: DINOv2 ViT-B/14 (facebook/dinov2-base) — frozen during head training.
"""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES, ShapeLinearHead

logger = logging.getLogger(__name__)


class ClevrShapeFolderDataset(Dataset):
    """Dataset layout: ``{root}/{split}/{cube|sphere|cylinder}/*.png``."""

    def __init__(self, root: Path, split: str, augment: bool = False):
        self.root = Path(root) / split
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset split not found: {self.root}")
        self.augment = augment
        self.samples: List[Tuple[Path, int]] = []
        for label_idx, shape in enumerate(CLEVR_SHAPES):
            class_dir = self.root / shape
            if not class_dir.exists():
                continue
            for path in sorted(class_dir.glob("*.png")):
                self.samples.append((path, label_idx))
        if not self.samples:
            raise FileNotFoundError(f"No PNG crops under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_pil(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))
        return img

    def __getitem__(self, idx: int) -> Tuple[Image.Image, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.augment:
            img = self._augment_pil(img)
        return img, label


class Dinov2ShapeModel(nn.Module):
    """Frozen DINOv2 encoder + trainable linear head."""

    def __init__(self, dinov2_dir: Path, device: str = "cuda"):
        super().__init__()
        from transformers import Dinov2Model

        self.dinov2_dir = Path(dinov2_dir)
        self.device = device
        self.backbone = Dinov2Model.from_pretrained(
            str(self.dinov2_dir), local_files_only=True
        )
        embed_dim = int(self.backbone.config.hidden_size)
        self.head = ShapeLinearHead(embed_dim, len(CLEVR_SHAPES))

    @property
    def embed_dim(self) -> int:
        return int(self.backbone.config.hidden_size)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.backbone(pixel_values=pixel_values)
        cls = outputs.last_hidden_state[:, 0, :]
        cls = torch.nn.functional.normalize(cls, dim=-1)
        return self.head(cls)

    def save_checkpoint(
        self,
        path: Path,
        *,
        val_accuracy: float,
        epoch: int,
        extra: Optional[dict] = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            dino_rel = str(self.dinov2_dir.relative_to(PROJECT_ROOT))
        except ValueError:
            dino_rel = str(self.dinov2_dir)
        payload = {
            "head_state_dict": self.head.state_dict(),
            "embed_dim": self.embed_dim,
            "classes": list(CLEVR_SHAPES),
            "dinov2_path": dino_rel,
            "val_accuracy": float(val_accuracy),
            "epoch": int(epoch),
            "backbone": "facebook/dinov2-base",
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        logger.info("Saved checkpoint → %s (val_acc=%.4f)", path, val_accuracy)

    @classmethod
    def load_head_from_checkpoint(
        cls,
        checkpoint_path: Path,
        dinov2_dir: Path,
        device: str = "cuda",
    ) -> Tuple["Dinov2ShapeModel", dict]:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = cls(dinov2_dir, device=device)
        if isinstance(ckpt, dict) and "head_state_dict" in ckpt:
            model.head.load_state_dict(ckpt["head_state_dict"])
            meta = {k: ckpt[k] for k in ("val_accuracy", "epoch", "classes") if k in ckpt}
        else:
            model.head.load_state_dict(ckpt)
            meta = {}
        model.to(device)
        model.freeze_backbone()
        model.eval()
        return model, meta


def _pil_collate(batch: list) -> Tuple[list, list]:
    images = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    return images, labels


def make_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = ClevrShapeFolderDataset(data_dir, "train", augment=True)
    val_ds = ClevrShapeFolderDataset(data_dir, "val", augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_pil_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_pil_collate,
    )
    return train_loader, val_loader


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def precision_recall_from_cm(cm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    pred_sum = cm.sum(axis=0).astype(float)
    true_sum = cm.sum(axis=1).astype(float)
    precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)
    recall = np.divide(tp, true_sum, out=np.zeros_like(tp), where=true_sum > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return precision, recall, f1
