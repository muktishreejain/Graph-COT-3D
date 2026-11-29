"""Mask–GT association strategies for occlusion-aware matching."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

MATCH_DIST_PX = 28.0


class AssociationStrategy(str, Enum):
    CENTROID_28 = "A_centroid_28px"
    POINT_IN_MASK = "B_point_in_mask"
    POINT_TO_MASK_28 = "C_point_to_mask_28px"
    MASK_PIXEL_CENTROID_28 = "D_visible_mask_centroid_28px"
    SHAPE_COMPLETED_CENTROID_28 = "E_shape_completed_centroid_28px"


@dataclass
class PredMask:
    pred_id: str
    mask: np.ndarray
    bbox: List[float]


def _bbox_centroid(bbox: List[float]) -> Tuple[float, float]:
    return (float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0


def mask_pixel_centroid(mask: np.ndarray) -> Tuple[float, float]:
    """Mean (x, y) of foreground mask pixels — visible-mask centroid."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 0.0, 0.0
    return float(xs.mean()), float(ys.mean())


def _mask_pixel_centroid(mask: np.ndarray) -> Tuple[float, float]:
    return mask_pixel_centroid(mask)


def recenter_bbox_on_point(bbox: List[float], cx: float, cy: float) -> List[float]:
    """Shift bbox so its center is (cx, cy), preserving width and height."""
    bw = float(bbox[2]) - float(bbox[0])
    bh = float(bbox[3]) - float(bbox[1])
    return [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]


def recenter_bbox_on_visible_centroid(bbox: List[float], mask: np.ndarray) -> List[float]:
    """Re-anchor 2D bbox on visible-mask pixel centroid (strategy D positioning)."""
    cx, cy = mask_pixel_centroid(mask)
    return recenter_bbox_on_point(bbox, cx, cy)


def _shape_completed_centroid(mask: np.ndarray) -> Tuple[float, float]:
    """Convex-hull centroid as shape-completed proxy."""
    ys, xs = np.where(mask)
    if ys.size < 3:
        return _mask_pixel_centroid(mask)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    hull = cv2.convexHull(pts)
    hx = hull[:, 0, 0].astype(np.float64)
    hy = hull[:, 0, 1].astype(np.float64)
    return float(hx.mean()), float(hy.mean())


def _point_to_mask_distance(px: float, py: float, mask: np.ndarray) -> float:
    ix, iy = int(round(px)), int(round(py))
    h, w = mask.shape
    if 0 <= iy < h and 0 <= ix < w and mask[iy, ix]:
        return 0.0
    inv = (~mask).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
    if 0 <= iy < h and 0 <= ix < w:
        return float(dist[iy, ix])
    # Clamp to nearest in-bounds pixel for off-image coords (rare)
    iy = min(max(iy, 0), h - 1)
    ix = min(max(ix, 0), w - 1)
    return float(dist[iy, ix])


def pair_eligibility_score(
    pred: PredMask,
    gt_px: float,
    gt_py: float,
    strategy: AssociationStrategy,
    *,
    max_dist: float = MATCH_DIST_PX,
) -> Optional[float]:
    """Lower score is better; None = ineligible."""
    if strategy == AssociationStrategy.CENTROID_28:
        cx, cy = _bbox_centroid(pred.bbox)
        d = float(np.hypot(gt_px - cx, gt_py - cy))
        return d if d < max_dist else None

    if strategy == AssociationStrategy.POINT_IN_MASK:
        ix, iy = int(round(gt_px)), int(round(gt_py))
        h, w = pred.mask.shape
        if 0 <= iy < h and 0 <= ix < w and pred.mask[iy, ix]:
            return 0.0
        return None

    if strategy == AssociationStrategy.POINT_TO_MASK_28:
        d = _point_to_mask_distance(gt_px, gt_py, pred.mask)
        return d if d < max_dist else None

    if strategy == AssociationStrategy.MASK_PIXEL_CENTROID_28:
        cx, cy = _mask_pixel_centroid(pred.mask)
        d = float(np.hypot(gt_px - cx, gt_py - cy))
        return d if d < max_dist else None

    if strategy == AssociationStrategy.SHAPE_COMPLETED_CENTROID_28:
        cx, cy = _shape_completed_centroid(pred.mask)
        d = float(np.hypot(gt_px - cx, gt_py - cy))
        return d if d < max_dist else None

    raise ValueError(f"Unknown strategy: {strategy}")


def match_masks_to_gt(
    preds: List[PredMask],
    gt_points: List[Tuple[int, float, float]],
    strategy: AssociationStrategy,
    *,
    max_dist: float = MATCH_DIST_PX,
) -> Tuple[int, int, int, List[dict]]:
    """Greedy one-to-one matching; returns tp, fp, fn, match_rows."""
    used_gt: set = set()
    used_pred: set = set()
    candidates: List[Tuple[float, int, int]] = []

    for pi, pred in enumerate(preds):
        for gi, gx, gy in gt_points:
            score = pair_eligibility_score(pred, gx, gy, strategy, max_dist=max_dist)
            if score is not None:
                candidates.append((score, pi, gi))

    candidates.sort(key=lambda x: x[0])
    matches: List[dict] = []
    for score, pi, gi in candidates:
        if pi in used_pred or gi in used_gt:
            continue
        used_pred.add(pi)
        used_gt.add(gi)
        matches.append({
            "pred_id": preds[pi].pred_id,
            "gt_index": gi,
            "score": round(score, 3),
            "strategy": strategy.value,
        })

    tp = len(matches)
    fp = len(preds) - tp
    fn = len(gt_points) - tp
    return tp, fp, fn, matches


def match_masks_to_gt_two_pass(
    preds: List[PredMask],
    gt_points: List[Tuple[int, float, float]],
    *,
    max_dist: float = MATCH_DIST_PX,
) -> Tuple[int, int, int, List[dict]]:
    """
    Two-pass occlusion-aware association (strategy D).

    Pass 1: bbox-centroid matching (unchanged baseline).
    Pass 2: visible-mask centroid matching for remaining unmatched GT/masks.
    """
    tp1, _, _, matches1 = match_masks_to_gt(
        preds, gt_points, AssociationStrategy.CENTROID_28, max_dist=max_dist,
    )
    matched_gt = {m["gt_index"] for m in matches1}
    matched_pred_ids = {m["pred_id"] for m in matches1}

    for m in matches1:
        m["pass"] = 1
        m["strategy"] = AssociationStrategy.CENTROID_28.value

    remaining_preds = [p for p in preds if p.pred_id not in matched_pred_ids]
    remaining_gt = [(gi, gx, gy) for gi, gx, gy in gt_points if gi not in matched_gt]

    if not remaining_preds or not remaining_gt:
        tp = len(matches1)
        return tp, len(preds) - tp, len(gt_points) - tp, matches1

    _, _, _, matches2 = match_masks_to_gt(
        remaining_preds,
        remaining_gt,
        AssociationStrategy.MASK_PIXEL_CENTROID_28,
        max_dist=max_dist,
    )
    for m in matches2:
        m["pass"] = 2
        m["strategy"] = AssociationStrategy.MASK_PIXEL_CENTROID_28.value

    all_matches = matches1 + matches2
    tp = len(all_matches)
    return tp, len(preds) - tp, len(gt_points) - tp, all_matches


def apply_association_bboxes(
    objects_3d: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    masks_by_id: Optional[Dict[str, dict]] = None,
) -> Dict[str, dict]:
    """Update each object's 2D bbox center to its visible-mask centroid."""
    updated: Dict[str, dict] = {}
    for oid, obj in objects_3d.items():
        rec = dict(obj)
        mask = object_masks.get(oid)
        if mask is not None:
            bbox = (masks_by_id or {}).get(oid, {}).get("bbox", rec.get("bbox", [0, 0, 1, 1]))
            rec["bbox"] = recenter_bbox_on_visible_centroid(bbox, mask)
        updated[oid] = rec
    return updated


def gt_proximity_to_masks(
    gt_px: float,
    gt_py: float,
    preds: List[PredMask],
) -> dict:
    """For one GT point, measure proximity to best overlapping mask."""
    inside = False
    best_ptm = 999.0
    best_mask_id = ""
    for pred in preds:
        ix, iy = int(round(gt_px)), int(round(gt_py))
        h, w = pred.mask.shape
        if 0 <= iy < h and 0 <= ix < w and pred.mask[iy, ix]:
            inside = True
        d = _point_to_mask_distance(gt_px, gt_py, pred.mask)
        if d < best_ptm:
            best_ptm = d
            best_mask_id = pred.pred_id
    return {
        "inside_mask": inside,
        "within_10px": best_ptm <= 10.0,
        "within_20px": best_ptm <= 20.0,
        "point_to_mask_dist_px": round(best_ptm, 2),
        "best_mask_id": best_mask_id,
    }
