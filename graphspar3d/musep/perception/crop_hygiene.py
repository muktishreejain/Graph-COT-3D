"""
Prepare SAM-derived crops for DINOv2 shape classification.

Training crops (CLEVR) use neutral gray backgrounds and tight square windows.
SAM saves bbox crops with black (0,0,0) outside the mask — a distribution shift.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from PIL import Image

# CLEVR render background (matches training crop borders).
CLEVR_BG_RGB: Tuple[int, int, int] = (140, 140, 140)

# Fractional padding around mask tight bbox (similar margin as CLEVR half-size crops).
DEFAULT_PAD_RATIO = 0.12


def load_mask_bool(mask_path: Path, image_size: Tuple[int, int]) -> np.ndarray:
    """Load mask PNG as boolean (H, W) at ``image_size`` (H, W)."""
    import cv2

    mask = np.array(Image.open(mask_path).convert("L")) > 127
    h, w = image_size
    if mask.shape != (h, w):
        mask_u8 = mask.astype(np.uint8) * 255
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = mask_u8 > 127
    return mask


def _square_bounds(
    x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int, pad_ratio: float,
) -> Tuple[int, int, int, int]:
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1)
    side = int(round(side * (1.0 + 2.0 * pad_ratio)))
    side = max(side, 8)
    nx1 = int(max(0, round(cx - side / 2)))
    ny1 = int(max(0, round(cy - side / 2)))
    nx2 = int(min(img_w, nx1 + side))
    ny2 = int(min(img_h, ny1 + side))
    # re-center if clipped
    if nx2 - nx1 < side and nx1 > 0:
        nx1 = max(0, nx2 - side)
    if ny2 - ny1 < side and ny1 > 0:
        ny1 = max(0, ny2 - side)
    return nx1, ny1, nx2, ny2


def prepare_scene_bbox_crop(
    image_rgb: np.ndarray,
    mask_full: np.ndarray,
    bbox: Sequence[float],
    *,
    pad_ratio: float = DEFAULT_PAD_RATIO,
    image_size: Tuple[int, int] | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Training-aligned crop: square window from the full scene (no mask compositing).

    Matches ``create_clevr_shape_dataset.py`` which saves raw scene rectangles
    with natural CLEVR background, shadows, and floor — not flat gray fill.
    """
    h, w = image_rgb.shape[:2]
    if image_size and (h, w) != image_size:
        raise ValueError(f"image size {h}x{w} != expected {image_size}")

    mask = mask_full.astype(bool)
    if mask.shape != (h, w):
        import cv2
        mask_u8 = mask.astype(np.uint8) * 255
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = mask_u8 > 127

    ys, xs = np.where(mask)
    if len(xs) == 0:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
    else:
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1

    x1, y1, x2, y2 = _square_bounds(x1, y1, x2, y2, w, h, pad_ratio)
    crop = image_rgb[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2]
    metrics = _crop_metrics(crop, crop_mask, (x1, y1, x2, y2), w, h, crop_mode="scene_bbox")
    return crop, metrics


def _crop_metrics(
    crop: np.ndarray,
    crop_mask: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    *,
    crop_mode: str,
    bg_color: Tuple[int, int, int] = CLEVR_BG_RGB,
) -> Dict[str, float]:
    import cv2

    mask_area = int(crop_mask.sum())
    crop_area = int(crop_mask.size)
    crop_h, crop_w = crop.shape[:2]
    x1, y1, x2, y2 = crop_box

    if crop_mode == "mask_composite":
        bg_pixels = ~crop_mask
    else:
        bg_pixels = np.ones(crop_mask.shape, dtype=bool)

    bg_rgb = crop[bg_pixels] if bg_pixels.any() else crop.reshape(-1, 3)
    clevr_bg = np.all(np.abs(bg_rgb.astype(np.int16) - np.array(bg_color)) <= 12, axis=1)
    flat_gray_bg_frac = float(clevr_bg.mean()) if len(clevr_bg) else 0.0

    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2]
    shadow_in_mask = float((v[crop_mask] < 45).mean()) if mask_area else 0.0
    visible_ratio = round(mask_area / max(crop_area, 1), 4)

    return {
        "crop_mode": crop_mode,
        "crop_width": float(crop_w),
        "crop_height": float(crop_h),
        "mask_area": float(mask_area),
        "crop_area": float(crop_area),
        "mask_to_crop_ratio": round(mask_area / max(crop_area, 1), 4),
        "background_fraction": round(1.0 - visible_ratio, 4),
        "visible_ratio": visible_ratio,
        "flat_gray_background_fraction": round(flat_gray_bg_frac, 4),
        "shadow_fraction_in_mask": round(shadow_in_mask, 4),
        "aspect_ratio": round(float(crop_w / max(crop_h, 1)), 4),
        "truncated": bool(x1 <= 0 or y1 <= 0 or x2 >= img_w or y2 >= img_h),
        "crop_box": [x1, y1, x2, y2],
    }


def prepare_shape_classifier_crop(
    image_rgb: np.ndarray,
    mask_full: np.ndarray,
    bbox: Sequence[float],
    *,
    bg_color: Tuple[int, int, int] = CLEVR_BG_RGB,
    pad_ratio: float = DEFAULT_PAD_RATIO,
    image_size: Tuple[int, int] | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Mask-aware square crop with CLEVR-gray background (post-transform tensor input).

    Returns (crop_rgb, metrics dict).
    """
    h, w = image_rgb.shape[:2]
    if image_size and (h, w) != image_size:
        raise ValueError(f"image size {h}x{w} != expected {image_size}")

    mask = mask_full.astype(bool)
    if mask.shape != (h, w):
        import cv2
        mask_u8 = mask.astype(np.uint8) * 255
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = mask_u8 > 127

    ys, xs = np.where(mask)
    if len(xs) == 0:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
    else:
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1

    x1, y1, x2, y2 = _square_bounds(x1, y1, x2, y2, w, h, pad_ratio)

    crop = image_rgb[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2]
    crop[~crop_mask] = np.array(bg_color, dtype=np.uint8)
    metrics = _crop_metrics(
        crop, crop_mask, (x1, y1, x2, y2), w, h, crop_mode="mask_composite", bg_color=bg_color,
    )
    return crop, metrics


def raw_sam_crop_metrics(crop_rgb: np.ndarray) -> Dict[str, float]:
    """Metrics for legacy SAM crop (black background outside mask)."""
    dark = (crop_rgb.sum(axis=2) < 30)
    fg = ~dark
    mask_area = int(fg.sum())
    crop_area = int(fg.size)
    h, w = crop_rgb.shape[:2]
    return {
        "mask_area": float(mask_area),
        "crop_area": float(crop_area),
        "mask_to_crop_ratio": round(mask_area / max(crop_area, 1), 4),
        "background_fraction": round(1.0 - mask_area / max(crop_area, 1), 4),
        "aspect_ratio": round(w / max(h, 1), 4),
        "truncated": False,
    }


def top2_margin(probs: Dict[str, float]) -> float:
    vals = sorted(float(v) for v in probs.values())
    if len(vals) < 2:
        return 0.0
    return round(vals[-1] - vals[-2], 4)
