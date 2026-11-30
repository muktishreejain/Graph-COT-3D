"""
DINOv2-based CLEVR material classifier (metal / rubber).

Falls back to image-statistics heuristic when trained head is missing.
"""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from graphspar3d.musep.models.dinov2_encoder import Dinov2Encoder
from graphspar3d.utils.material_classifier import predict_material

logger = logging.getLogger(__name__)

CLEVR_MATERIALS = ("metal", "rubber")


class MaterialLinearHead(nn.Module):
    def __init__(self, in_dim: int = 768, n_classes: int = 2):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class Dinov2MaterialClassifier:
    """Predict metal vs rubber from SAM crops via DINOv2 + trained linear head."""

    def __init__(
        self,
        checkpoint_dir: Path,
        material_checkpoint: Optional[Path] = None,
        device: str = "cuda",
        reliable_threshold: float = 0.55,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.material_checkpoint = Path(material_checkpoint) if material_checkpoint else (
            PROJECT_ROOT / "checkpoints" / "material_classifier_best.pth"
        )
        self.device = device
        self.reliable_threshold = reliable_threshold
        self._encoder: Optional[Dinov2Encoder] = None
        self._head: Optional[MaterialLinearHead] = None
        self._use_fallback = False

    def load_model(self, encoder: Optional[Dinov2Encoder] = None) -> None:
        from graphspar3d.utils.model_load_tracker import record_model_load
        record_model_load("MaterialClassifier")
        if encoder is not None:
            self._encoder = encoder
        else:
            self._encoder = Dinov2Encoder(self.checkpoint_dir, device=self.device)
            self._encoder.load_model()

        if not self.material_checkpoint.exists():
            logger.warning(
                "[MaterialClassifier] Checkpoint missing %s — using heuristic fallback",
                self.material_checkpoint,
            )
            self._use_fallback = True
            return

        ckpt = torch.load(self.material_checkpoint, map_location="cpu", weights_only=False)
        state = ckpt["head_state_dict"] if isinstance(ckpt, dict) and "head_state_dict" in ckpt else ckpt
        embed_dim = int(ckpt.get("embed_dim", self._encoder.embed_dim)) if isinstance(ckpt, dict) else self._encoder.embed_dim
        self._head = MaterialLinearHead(embed_dim, len(CLEVR_MATERIALS))
        self._head.load_state_dict(state)
        self._head = self._head.to(self.device).eval()
        logger.info("[MaterialClassifier] Loaded head from %s", self.material_checkpoint)

    @torch.no_grad()
    def predict(self, crop_rgb: np.ndarray) -> dict:
        if self._use_fallback or self._head is None:
            material, conf, _ = predict_material(crop_rgb)
            return {
                "material_prediction": material,
                "material_confidence": conf,
                "material_reliable": conf >= self.reliable_threshold,
                "material_source": "heuristic_fallback",
            }

        emb = self._encoder.encode_crop(crop_rgb)
        emb_t = torch.from_numpy(emb).float().unsqueeze(0).to(self.device)
        logits = self._head(emb_t).cpu().numpy()[0]
        exp_l = np.exp(logits - logits.max())
        probs = exp_l / exp_l.sum()
        best_idx = int(np.argmax(probs))
        conf = float(probs[best_idx])
        return {
            "material_prediction": CLEVR_MATERIALS[best_idx],
            "material_confidence": round(conf, 4),
            "material_reliable": conf >= self.reliable_threshold,
            "material_source": "clevr_dinov2",
            "material_probabilities": {m: round(float(probs[i]), 4) for i, m in enumerate(CLEVR_MATERIALS)},
        }
