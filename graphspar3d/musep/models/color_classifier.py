"""
DINOv2-based CLEVR color classifier (8 classes).

Falls back to HSV heuristic when trained head checkpoint is missing.
"""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from graphspar3d.psg3d.graph.scene_graph_builder import classify_color_with_confidence
from graphspar3d.musep.models.dinov2_encoder import Dinov2Encoder

logger = logging.getLogger(__name__)

CLEVR_COLORS = ("gray", "red", "blue", "green", "yellow", "brown", "purple", "cyan")


class ColorLinearHead(nn.Module):
    def __init__(self, in_dim: int = 768, n_classes: int = 8):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class Dinov2ColorClassifier:
    """Predict CLEVR color from SAM crops via DINOv2 + trained linear head."""

    def __init__(
        self,
        checkpoint_dir: Path,
        color_checkpoint: Optional[Path] = None,
        device: str = "cuda",
        reliable_threshold: float = 0.55,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.color_checkpoint = Path(color_checkpoint) if color_checkpoint else (
            PROJECT_ROOT / "checkpoints" / "color_classifier_best.pth"
        )
        self.device = device
        self.reliable_threshold = reliable_threshold
        self._encoder: Optional[Dinov2Encoder] = None
        self._head: Optional[ColorLinearHead] = None
        self._use_fallback = False

    def load_model(self, encoder: Optional[Dinov2Encoder] = None) -> None:
        from graphspar3d.utils.model_load_tracker import record_model_load
        record_model_load("ColorClassifier")
        if encoder is not None:
            self._encoder = encoder
        else:
            self._encoder = Dinov2Encoder(self.checkpoint_dir, device=self.device)
            self._encoder.load_model()

        if not self.color_checkpoint.exists():
            logger.warning(
                "[ColorClassifier] Checkpoint missing %s — using HSV fallback",
                self.color_checkpoint,
            )
            self._use_fallback = True
            return

        ckpt = torch.load(self.color_checkpoint, map_location="cpu", weights_only=False)
        state = ckpt["head_state_dict"] if isinstance(ckpt, dict) and "head_state_dict" in ckpt else ckpt
        embed_dim = int(ckpt.get("embed_dim", self._encoder.embed_dim)) if isinstance(ckpt, dict) else self._encoder.embed_dim
        self._head = ColorLinearHead(embed_dim, len(CLEVR_COLORS))
        self._head.load_state_dict(state)
        self._head = self._head.to(self.device).eval()
        logger.info("[ColorClassifier] Loaded head from %s", self.color_checkpoint)

    @torch.no_grad()
    def predict(
        self,
        crop_rgb: np.ndarray,
        crop_mask: Optional[np.ndarray] = None,
    ) -> dict:
        if self._use_fallback or self._head is None:
            color, conf = classify_color_with_confidence(crop_rgb, mask=crop_mask)
            reliable = conf >= self.reliable_threshold and color != "unknown"
            return {
                "color_prediction": color,
                "color_confidence": conf,
                "color_reliable": reliable,
                "color_source": "hsv_fallback",
            }

        emb = self._encoder.encode_crop(crop_rgb)
        emb_t = torch.from_numpy(emb).float().unsqueeze(0).to(self.device)
        logits = self._head(emb_t).cpu().numpy()[0]
        exp_l = np.exp(logits - logits.max())
        probs = exp_l / exp_l.sum()
        best_idx = int(np.argmax(probs))
        conf = float(probs[best_idx])
        color = CLEVR_COLORS[best_idx]
        return {
            "color_prediction": color,
            "color_confidence": round(conf, 4),
            "color_reliable": conf >= self.reliable_threshold,
            "color_source": "clevr_dinov2",
            "color_probabilities": {c: round(float(probs[i]), 4) for i, c in enumerate(CLEVR_COLORS)},
        }
