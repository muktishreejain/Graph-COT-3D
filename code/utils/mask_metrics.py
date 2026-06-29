"""Mask geometry helpers (inference-time)."""

from __future__ import annotations

import cv2
import numpy as np


def mask_compactness(mask: np.ndarray) -> float:
    """4*pi*area/perimeter^2 for the largest external contour."""
    fg = mask.astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    perim = float(cv2.arcLength(c, True))
    if perim < 1e-6 or area < 1.0:
        return 0.0
    return float(4.0 * np.pi * area / (perim * perim))
