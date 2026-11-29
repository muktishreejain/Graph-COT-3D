"""
DINOv2-based CLEVR shape classifier.

Primary prediction from DINOv2 ViT-B/14 embedding + CLEVR-trained linear head.
"""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from graphspar3d.musep.models.dinov2_encoder import Dinov2Encoder

logger = logging.getLogger(__name__)

CLEVR_SHAPES = ("cube", "sphere", "cylinder")


class ShapeLinearHead(nn.Module):
    def __init__(self, in_dim: int = 768, n_classes: int = 3):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class Dinov2ShapeClassifier:
    """Predict cube / sphere / cylinder from SAM crops via DINOv2 + trained head."""

    def __init__(
        self,
        checkpoint_dir: Path,
        shape_checkpoint: Optional[Path] = None,
        head_path: Optional[Path] = None,
        device: str = "cuda",
        geometry_blend_weight: float = 0.15,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.shape_checkpoint = Path(shape_checkpoint) if shape_checkpoint else (
            PROJECT_ROOT / "checkpoints" / "shape_classifier_best.pth"
        )
        # Legacy override (deprecated)
        self.head_path = Path(head_path) if head_path else None
        self.device = device
        self.geometry_blend_weight = geometry_blend_weight
        self._encoder = Dinov2Encoder(checkpoint_dir, device=device)
        self._head: Optional[ShapeLinearHead] = None

    def load_model(self) -> None:
        from graphspar3d.utils.model_load_tracker import record_model_load
        record_model_load("ShapeClassifier")
        self._encoder.load_model()
        ckpt_path = self.head_path or self.shape_checkpoint
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Shape classifier checkpoint missing: {ckpt_path}\n"
                "Create dataset: python tools/train/create_clevr_shape_dataset.py\n"
                "Train: python tools/train/train_shape_classifier.py"
            )

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "head_state_dict" in ckpt:
            state = ckpt["head_state_dict"]
            embed_dim = int(ckpt.get("embed_dim", self._encoder.embed_dim))
        else:
            state = ckpt
            embed_dim = self._encoder.embed_dim

        self._head = ShapeLinearHead(embed_dim, len(CLEVR_SHAPES))
        self._head.load_state_dict(state)
        self._head = self._head.to(self.device).eval()
        logger.info("[ShapeClassifier] Loaded CLEVR head from %s", ckpt_path)

    def unload_model(self) -> None:
        self._encoder.unload_model()
        self._head = None

    @torch.no_grad()
    def _logits_from_embedding(self, emb: np.ndarray) -> np.ndarray:
        if self._head is None:
            raise RuntimeError("Call load_model() first.")
        emb_t = torch.from_numpy(emb).float().unsqueeze(0).to(self.device)
        logits = self._head(emb_t)
        return logits.cpu().numpy()[0]

    def predict_raw(self, crop_rgb: np.ndarray) -> dict:
        """Classifier output without geometry logit blending (inference default)."""
        emb = self._encoder.encode_crop(crop_rgb)
        emb_norm = float(np.linalg.norm(emb))
        logits = self._logits_from_embedding(emb)
        exp_l = np.exp(logits - logits.max())
        probs = exp_l / exp_l.sum()
        best_idx = int(np.argmax(probs))
        sorted_p = sorted(float(p) for p in probs)
        margin = round(sorted_p[-1] - sorted_p[-2], 4) if len(sorted_p) >= 2 else 0.0
        sorted_shapes = sorted(CLEVR_SHAPES, key=lambda s: probs[CLEVR_SHAPES.index(s)], reverse=True)
        return {
            "shape": CLEVR_SHAPES[best_idx],
            "shape_confidence": round(float(probs[best_idx]), 4),
            "top2_margin": margin,
            "top1": sorted_shapes[0],
            "top2": sorted_shapes[1] if len(sorted_shapes) > 1 else sorted_shapes[0],
            "shape_probabilities": {
                s: round(float(probs[i]), 4) for i, s in enumerate(CLEVR_SHAPES)
            },
            "logits": {s: round(float(logits[i]), 6) for i, s in enumerate(CLEVR_SHAPES)},
            "shape_source": "clevr_dinov2",
            "checkpoint": str(self.shape_checkpoint.resolve()),
            "dinov2_embedding_norm": round(emb_norm, 4),
            "embedding": emb,
        }

    def predict(
        self,
        crop_rgb: np.ndarray,
        geometry_hint: Optional[Tuple[str, float]] = None,
    ) -> dict:
        out = self.predict_raw(crop_rgb)
        if geometry_hint and geometry_hint[1] > 0.5:
            hint_shape, hint_conf = geometry_hint
            if hint_shape in CLEVR_SHAPES:
                logits = np.array([out["logits"][s] for s in CLEVR_SHAPES], dtype=np.float64)
                idx = CLEVR_SHAPES.index(hint_shape)
                logits[idx] += self.geometry_blend_weight * hint_conf * 2.0
                exp_l = np.exp(logits - logits.max())
                probs = exp_l / exp_l.sum()
                best_idx = int(np.argmax(probs))
                sorted_p = sorted(float(p) for p in probs)
                out["shape"] = CLEVR_SHAPES[best_idx]
                out["shape_confidence"] = round(float(probs[best_idx]), 4)
                out["top2_margin"] = round(sorted_p[-1] - sorted_p[-2], 4)
                out["shape_probabilities"] = {
                    s: round(float(probs[i]), 4) for i, s in enumerate(CLEVR_SHAPES)
                }
                out["logits"] = {s: round(float(logits[i]), 6) for i, s in enumerate(CLEVR_SHAPES)}
                out["shape_source"] = "clevr_dinov2_geom_blend"
        out.pop("top1", None)
        out.pop("top2", None)
        return out

    def predict_batch(
        self,
        crops: Dict[str, np.ndarray],
        geometry_hints: Optional[Dict[str, Tuple[str, float]]] = None,
    ) -> Dict[str, dict]:
        geometry_hints = geometry_hints or {}
        out: Dict[str, dict] = {}
        for oid, crop in crops.items():
            out[oid] = self.predict(crop, geometry_hints.get(oid))
        return out


def save_shape_debug(
    predictions: Dict[str, dict],
    output_path: Path,
) -> Path:
    """Write shape_debug.json without full embedding vectors."""
    entries = []
    for oid, pred in sorted(predictions.items()):
        entries.append({
            "id": oid,
            "shape_prediction": pred["shape"],
            "shape_confidence": pred["shape_confidence"],
            "shape_probabilities": pred["shape_probabilities"],
            "dinov2_embedding_norm": pred["dinov2_embedding_norm"],
            "shape_source": pred.get("shape_source", "clevr_dinov2"),
        })
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"objects": entries, "num_objects": len(entries)}, f, indent=2)
    return output_path
