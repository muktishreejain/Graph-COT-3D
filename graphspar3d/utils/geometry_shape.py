"""
Geometry shape hints — SUPPORTING EVIDENCE ONLY.

Not used as primary classifier. See models/shape_classifier.py (DINOv2).
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

CLEVR_SHAPES = ("cube", "sphere", "cylinder")

# Soft scores only — no hard thresholds that force cylinder
_SUPPORT_WEIGHTS = {
    "cube": lambda d: float(np.clip(1.2 - d["elongation"], 0, 1)) * d["compactness"],
    "sphere": lambda d: d["sphericity"] * d["compactness"],
    "cylinder": lambda d: float(np.clip(d["elongation"] - 1.0, 0, 1)) * (1.0 - d["sphericity"] * 0.5),
}


def compute_shape_descriptors(extent: Sequence[float]) -> Dict[str, float]:
    dims = sorted(abs(float(v)) for v in extent[:3])
    a, b, c = [max(d, 1e-8) for d in dims]
    volume = a * b * c
    elongation = c / b
    compactness = a / c
    sphericity = (np.pi ** (1 / 3) * (6 * volume) ** (2 / 3)) / max(2 * (a * b + b * c + a * c), 1e-8)
    return {
        "volume": float(volume),
        "elongation": float(elongation),
        "compactness": float(compactness),
        "sphericity": float(min(1.0, sphericity)),
        "aspect_xy": float(b / a),
        "aspect_z": float(c / a),
    }


def geometry_shape_hint(extent: Sequence[float]) -> Tuple[str, float]:
    """Soft geometry hint (shape, confidence) — never used alone as primary."""
    desc = compute_shape_descriptors(extent)
    scores = {s: float(np.clip(_SUPPORT_WEIGHTS[s](desc), 0.0, 1.0)) for s in CLEVR_SHAPES}
    total = sum(scores.values()) + 1e-8
    probs = {k: v / total for k, v in scores.items()}
    best = max(probs, key=probs.get)
    return best, round(probs[best], 4)


# Deprecated — do not use for primary classification
def classify_shape_from_extent(extent: Sequence[float]) -> Tuple[str, float, str]:
    shape, conf = geometry_shape_hint(extent)
    return shape, conf, "geometry_hint"
