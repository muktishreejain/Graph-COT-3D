"""
Improved CLEVR material classification from masked crops.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _masked_pixels(crop_rgb: np.ndarray) -> tuple:
    mask = (crop_rgb > 10).any(axis=2)
    if mask.sum() < 10:
        return None, None, None
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(float)
    return mask, hsv, gray


def extract_material_features(crop_rgb: np.ndarray) -> dict:
    """Compute material-relevant features inside the SAM mask."""
    mask, hsv, gray = _masked_pixels(crop_rgb)
    if mask is None:
        return {
            "highlight_ratio": 0.0,
            "brightness_variance": 0.0,
            "saturation_variance": 0.0,
            "texture_variance": 0.0,
        }

    vals = gray[mask]
    sat = hsv[:, :, 1][mask].astype(float)
    mean_v = float(vals.mean())
    max_v = float(vals.max())
    highlight_ratio = max_v / max(mean_v, 1.0)

    # Local texture via Laplacian variance
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    tex = lap[mask]

    return {
        "highlight_ratio": round(highlight_ratio, 4),
        "brightness_variance": round(float(vals.var()), 4),
        "saturation_variance": round(float(sat.var()), 4),
        "texture_variance": round(float(tex.var()), 4),
    }


def predict_material(crop_rgb: np.ndarray) -> Tuple[str, float, dict]:
    """
    Predict metal vs rubber with confidence from crop features.

    Returns:
        (material, material_confidence, features_dict)
    """
    feats = extract_material_features(crop_rgb)
    hr = feats["highlight_ratio"]
    bv = feats["brightness_variance"]
    sv = feats["saturation_variance"]
    tv = feats["texture_variance"]

    # Weighted score toward metal (specular + high local contrast)
    metal_score = (
        0.45 * min(1.0, max(0.0, (hr - 1.3) / 1.2))
        + 0.25 * min(1.0, bv / 800.0)
        + 0.15 * min(1.0, tv / 500.0)
        + 0.15 * min(1.0, sv / 2000.0)
    )
    rubber_score = 1.0 - metal_score * 0.85

    if metal_score >= rubber_score:
        conf = float(np.clip(0.5 + metal_score * 0.5, 0.5, 0.98))
        return "metal", round(conf, 4), feats
    conf = float(np.clip(0.5 + rubber_score * 0.5, 0.5, 0.98))
    return "rubber", round(conf, 4), feats
