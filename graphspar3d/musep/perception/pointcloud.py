"""Extract per-object VGGT point clouds from mask + point map (no new models)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def load_mask(mask_path: Path, target_size: Tuple[int, int]) -> np.ndarray:
    """Load binary mask PNG and resize to (H, W) if needed."""
    import cv2

    mask = np.array(Image.open(mask_path).convert("L")) > 127
    h_t, w_t = target_size
    if mask.shape != (h_t, w_t):
        mask_u8 = mask.astype(np.uint8) * 255
        mask_u8 = cv2.resize(mask_u8, (w_t, h_t), interpolation=cv2.INTER_NEAREST)
        mask = mask_u8 > 127
    return mask


def resize_mask(mask: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    import cv2

    h_t, w_t = target_size
    if mask.shape == (h_t, w_t):
        return mask
    mask_u8 = mask.astype(np.uint8) * 255
    mask_u8 = cv2.resize(mask_u8, (w_t, h_t), interpolation=cv2.INTER_NEAREST)
    return mask_u8 > 127


def extract_object_points(
    point_map: np.ndarray,
    mask_path: Path,
    image_size: Tuple[int, int],
    *,
    min_points: int = 20,
) -> np.ndarray:
    """
    Project a 2D mask onto the VGGT point map and return valid (N, 3) points.
    """
    if point_map.ndim != 3 or point_map.shape[2] != 3:
        raise ValueError(f"point_map must be (H, W, 3), got {point_map.shape}")

    h_pm, w_pm = point_map.shape[:2]
    mask_orig = load_mask(mask_path, image_size)
    mask_pm = resize_mask(mask_orig, (h_pm, w_pm))

    pts = point_map[mask_pm]
    valid = np.isfinite(pts).all(axis=1)
    pts = pts[valid]
    if len(pts) < min_points:
        return np.zeros((0, 3), dtype=np.float64)
    return pts.astype(np.float64)
