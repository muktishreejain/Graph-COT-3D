"""Local DINOv2 encoder for attribute recognition (offline-only)."""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import logging
from pathlib import Path
from typing import List, Sequence, Union

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)



class Dinov2Encoder:
    """Load DINOv2 from ``checkpoints/dinov2_vitb14`` with local_files_only."""

    def __init__(
        self,
        checkpoint_dir: Union[str, Path],
        device: str = "cuda",
        image_size: int = 224,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.image_size = image_size
        self._model = None
        self._processor = None
        self._embed_dim = 768

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def load_model(self) -> None:
        from graphspar3d.utils.model_load_tracker import record_model_load, record_model_load_complete
        t0 = record_model_load("DINOv2")
        if not self.checkpoint_dir.exists():
            raise FileNotFoundError(
                f"DINOv2 checkpoint missing: {self.checkpoint_dir}\n"
                "Run: python scripts/setup_dinov2_checkpoint.py  (backbone only)"
            )
        if not (self.checkpoint_dir / "config.json").exists():
            raise FileNotFoundError(
                f"DINOv2 config.json not found under {self.checkpoint_dir}"
            )

        from transformers import AutoImageProcessor, Dinov2Model

        logger.info("[DINOv2] Loading from %s (local_only=True)", self.checkpoint_dir)
        self._processor = AutoImageProcessor.from_pretrained(
            str(self.checkpoint_dir), local_files_only=True
        )
        self._model = Dinov2Model.from_pretrained(
            str(self.checkpoint_dir), local_files_only=True
        )
        self._model = self._model.to(self.device).eval()
        self._embed_dim = int(self._model.config.hidden_size)
        logger.info("[DINOv2] Loaded (dim=%d)", self._embed_dim)
        record_model_load_complete("DINOv2", t0)

    def unload_model(self) -> None:
        from graphspar3d.utils.model_load_tracker import record_model_unload
        record_model_unload("DINOv2")
        self._model = None
        self._processor = None
        from graphspar3d.utils.gpu_memory import release_gpu_memory

        release_gpu_memory("DINOv2 unload")
        logger.info("[DINOv2] Unloaded — CUDA cache cleared.")

    @torch.no_grad()
    def encode_images(self, images: Sequence[Union[Image.Image, np.ndarray]]) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call load_model() first.")

        pil_images: List[Image.Image] = []
        for img in images:
            if isinstance(img, np.ndarray):
                pil_images.append(Image.fromarray(img.astype(np.uint8)).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB"))

        inputs = self._processor(images=pil_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self._model(**inputs)
        cls_tokens = outputs.last_hidden_state[:, 0, :]
        cls_tokens = torch.nn.functional.normalize(cls_tokens, dim=-1)
        return cls_tokens.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        return self.encode_images([crop_rgb])[0]
