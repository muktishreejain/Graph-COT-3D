"""
One-time setup: download DINOv2 ViT-B/14 backbone to models/checkpoints/dinov2.

Shape classification head is trained separately on real CLEVR crops:
  python scripts/create_clevr_shape_dataset.py
  python train_shape_classifier.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DINOV2_DIR = PROJECT_ROOT / "models" / "checkpoints" / "dinov2"


def main() -> None:
    DINOV2_DIR.mkdir(parents=True, exist_ok=True)

    if (DINOV2_DIR / "config.json").exists() and (
        (DINOV2_DIR / "model.safetensors").exists() or (DINOV2_DIR / "pytorch_model.bin").exists()
    ):
        print(f"DINOv2 backbone already present at {DINOV2_DIR}")
        return

    print(f"Downloading facebook/dinov2-base → {DINOV2_DIR}")
    import os
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import snapshot_download
    snapshot_download("facebook/dinov2-base", local_dir=str(DINOV2_DIR))
    print("DINOv2 backbone saved.")
    print("Next: python scripts/create_clevr_shape_dataset.py")
    print("      python train_shape_classifier.py")


if __name__ == "__main__":
    main()
