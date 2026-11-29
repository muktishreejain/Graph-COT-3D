"""
Quick single-image shape classification test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES, Dinov2ShapeClassifier
from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Test shape classifier on one image")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "shape_classifier_best.pth")
    parser.add_argument("--dinov2_dir", type=Path, default=None)
    parser.add_argument("--image", type=Path, required=True, help="Object crop or full scene image")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    dinov2_dir = args.dinov2_dir or resolve_dinov2_dir()
    checkpoint = args.checkpoint.resolve()
    image_path = args.image.resolve()
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            "Train first: python tools/train/train_shape_classifier.py"
        )

    clf = Dinov2ShapeClassifier(
        checkpoint_dir=dinov2_dir,
        shape_checkpoint=checkpoint,
        device=device,
    )
    clf.load_model()

    crop = np.array(Image.open(image_path).convert("RGB"))
    result = clf.predict(crop)
    clf.unload_model()

    print(json.dumps({
        "image": str(image_path),
        "checkpoint": str(checkpoint),
        "shape": result["shape"],
        "confidence": result["shape_confidence"],
        "probabilities": result["shape_probabilities"],
        "source": result["shape_source"],
    }, indent=2))


if __name__ == "__main__":
    main()
