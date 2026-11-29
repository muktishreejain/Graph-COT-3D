"""Occlusion edge helpers — mask overlap + depth (smaller z = nearer occluder)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class OcclusionEdgeConfig:
    """Thresholds from configs/clevr.yaml ``occlusion`` + ``scene_graph``."""

    min_mask_overlap: float = 0.03
    depth_min_separation: float = 0.01
    mask_dilate_px: int = 5
    score_min: float = 0.05

    @classmethod
    def from_merged_config(cls, cfg: dict) -> "OcclusionEdgeConfig":
        occ = cfg.get("occlusion", {})
        sg = cfg.get("scene_graph", {})
        return cls(
            min_mask_overlap=float(occ.get("min_mask_overlap", 0.03)),
            depth_min_separation=float(
                occ.get("depth_min_separation", sg.get("occlusion_depth_threshold", 0.01))
            ),
            mask_dilate_px=int(occ.get("mask_dilate_px", 5)),
            score_min=float(occ.get("score_min", sg.get("occlusion_score_min", 0.05))),
        )


def _dilate_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0:
        return mask.astype(bool)
    k = 2 * radius_px + 1
    kernel = np.ones((k, k), np.uint8)
    dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return dilated.astype(bool)


def mask_overlap_on_occluded(
    mask_occluded: np.ndarray,
    mask_occluder: np.ndarray,
    *,
    dilate_occluder_px: int = 0,
) -> float:
    """Fraction of the farther object's mask overlapping the nearer occluder."""
    fg = mask_occluded.astype(bool)
    occ = _dilate_mask(mask_occluder, dilate_occluder_px)
    area = int(fg.sum())
    if area < 1:
        return 0.0
    return float((fg & occ).sum()) / area


def occlusion_pair_score(
    mask_occluded: np.ndarray,
    mask_occluder: np.ndarray,
    depth_occluded: float,
    depth_occluder: float,
    cfg: OcclusionEdgeConfig,
) -> Tuple[bool, float]:
    """
    True when occluder is nearer (smaller z) with sufficient overlap and depth gap.

    Convention matches CLEVR pixel_coords: smaller depth = closer to camera.
    """
    if depth_occluder >= depth_occluded:
        return False, 0.0
    gap = float(depth_occluded - depth_occluder)
    if gap < cfg.depth_min_separation:
        return False, 0.0
    overlap = mask_overlap_on_occluded(
        mask_occluded, mask_occluder, dilate_occluder_px=cfg.mask_dilate_px,
    )
    if overlap < cfg.min_mask_overlap:
        return False, 0.0
    depth_factor = min(1.0, gap / max(cfg.depth_min_separation, 1e-6))
    score = float(min(1.0, overlap * depth_factor))
    return score >= cfg.score_min, score


def mask_occlusion_score(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    depth_a: float,
    depth_b: float,
    *,
    depth_margin_scale: float = 0.05,
) -> float:
    """
    Legacy score: fraction of A occluded by B when B is in front (smaller z).

    Prefer ``occlusion_pair_score`` for edge emission.
    """
    if mask_a.shape != mask_b.shape:
        return 0.0
    inter = mask_a & mask_b
    area_a = int(mask_a.sum())
    if area_a < 1:
        return 0.0
    overlap_frac = float(inter.sum()) / area_a
    if depth_b >= depth_a:
        return 0.0
    depth_margin = max(0.0, depth_a - depth_b)
    scale = max(depth_margin_scale, 1e-6)
    return float(min(1.0, overlap_frac * min(1.0, depth_margin / scale)))


def load_binary_mask(mask_path, target_size=None) -> np.ndarray:
    """Load mask PNG as boolean array, optionally resized to (H, W)."""
    from pathlib import Path

    import cv2
    from PIL import Image

    mask_path = Path(mask_path)
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    if target_size is not None:
        h, w = target_size
        if mask.shape != (h, w):
            mask_u8 = mask.astype(np.uint8) * 255
            mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = mask_u8 > 127
    return mask


def load_masks_for_objects(
    masks_data: list,
    stage2_dir,
    image_size: Tuple[int, int],
) -> dict:
    """Load all object masks keyed by id."""
    from pathlib import Path

    stage2_dir = Path(stage2_dir)
    h, w = image_size
    out: dict = {}
    for m in masks_data:
        obj_id = m["id"]
        mask_path = stage2_dir / m.get("mask_path", f"masks/{obj_id}_mask.png")
        if mask_path.exists():
            out[obj_id] = load_binary_mask(mask_path, (h, w))
    return out
