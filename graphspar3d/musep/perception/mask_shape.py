"""2D mask contour evidence for geometry-assisted shape correction."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import cv2
import numpy as np

from graphspar3d.musep.perception.extent_utils import z_xy_axis_ratio

CLEVR_SHAPES = ("cube", "sphere", "cylinder")


def analyze_mask_shape(mask: np.ndarray) -> dict:
    """
    Extract top-face contour cues from a boolean SAM mask (image-plane projection).

    Returns circularity, rectangularity, top_face label, and soft shape probabilities.
    """
    mask = mask.astype(bool)
    if mask.sum() < 20:
        return _empty_evidence()

    mask_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _empty_evidence()

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    peri = float(cv2.arcLength(cnt, True))
    if area < 10 or peri < 1e-3:
        return _empty_evidence()

    circularity = float(4.0 * math.pi * area / (peri * peri))
    circularity = float(np.clip(circularity, 0.0, 1.0))

    rect = cv2.minAreaRect(cnt)
    rect_w, rect_h = rect[1]
    rect_area = float(max(rect_w, 1e-3) * max(rect_h, 1e-3))
    rectangularity = float(np.clip(area / rect_area, 0.0, 1.0))
    box_aspect = float(min(rect_w, rect_h) / max(max(rect_w, rect_h), 1e-3))

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(np.clip(area / max(hull_area, 1e-3), 0.0, 1.0))

    if circularity >= 0.88 or (circularity >= 0.80 and rectangularity >= 0.72):
        top_face = "circular"
    elif rectangularity >= 0.86 and box_aspect >= 0.72:
        top_face = "square"
    else:
        top_face = "ambiguous"

    shape_probs = _probs_from_top_face(top_face, circularity, rectangularity, box_aspect)
    confidence = float(max(shape_probs.values()))

    return {
        "top_face": top_face,
        "circularity": round(circularity, 4),
        "rectangularity": round(rectangularity, 4),
        "solidity": round(solidity, 4),
        "box_aspect": round(box_aspect, 4),
        "aspect_ratio": round(box_aspect, 4),
        "contour_area": round(area, 1),
        "shape_probs": shape_probs,
        "confidence": round(confidence, 4),
    }


def _empty_evidence() -> dict:
    uniform = {s: round(1.0 / 3, 4) for s in CLEVR_SHAPES}
    return {
        "top_face": "ambiguous",
        "circularity": 0.0,
        "rectangularity": 0.0,
        "solidity": 0.0,
        "box_aspect": 0.0,
        "contour_area": 0.0,
        "shape_probs": uniform,
        "confidence": 0.33,
    }


def _probs_from_top_face(
    top_face: str,
    circularity: float,
    rectangularity: float,
    box_aspect: float,
) -> Dict[str, float]:
    probs = {s: 0.08 for s in CLEVR_SHAPES}
    if top_face == "square":
        probs["cube"] = 0.55 + 0.25 * rectangularity
        probs["sphere"] = 0.12
        probs["cylinder"] = 0.15
    elif top_face == "circular":
        # Circular top supports sphere OR cylinder — never force cylinder alone.
        circ_strength = 0.45 + 0.35 * circularity
        probs["sphere"] = circ_strength * 0.5
        probs["cylinder"] = circ_strength * 0.5
        probs["cube"] = max(0.05, 0.25 - 0.15 * circularity)
    else:
        probs["cube"] = 0.34
        probs["sphere"] = 0.33
        probs["cylinder"] = 0.33
        probs["cube"] += 0.08 * rectangularity * box_aspect
    total = sum(probs.values()) + 1e-8
    return {s: round(float(probs[s] / total), 4) for s in CLEVR_SHAPES}


def disambiguate_circular_top(
    extent: Sequence[float],
    *,
    xy_tol: float = 0.18,
    z_diff_thresh: float = 0.15,
) -> Optional[str]:
    """
    Given a circular top-face, use VGGT extent ratios to pick sphere vs cylinder.

    sphere:  extent_x ≈ extent_y ≈ extent_z
    cylinder: extent_x ≈ extent_y, extent_z differs
    """
    # Use VGGT axis order (x, y in-plane; z depth) — not sorted AABB dims.
    e = [abs(float(v)) for v in (extent or [0, 0, 0])[:3]]
    if len(e) < 3:
        return None
    xy_mean = (e[0] + e[1]) / 2.0
    if xy_mean < 1e-6:
        return None
    xy_close = abs(e[0] - e[1]) / xy_mean <= xy_tol
    z_vs_xy = e[2] / xy_mean
    z_near_xy = abs(z_vs_xy - 1.0) <= z_diff_thresh
    z_differs = z_vs_xy >= (1.0 + z_diff_thresh) or z_vs_xy <= (1.0 - z_diff_thresh)

    if xy_close and z_near_xy:
        return "sphere"
    if xy_close and z_differs:
        return "cylinder"
    return None


def combine_geometry_evidence(
    mask_evidence: Optional[dict],
    extent: Sequence[float],
    geom_pc_probs: Optional[Dict[str, float]],
    geometry_reliability: float,
    *,
    z_collapsed: bool,
    clf_probs: Optional[Dict[str, float]] = None,
    classifier_uncertain: bool = False,
) -> Dict[str, float]:
    """Fuse mask contour, extent, VGGT point cloud, and (when uncertain) DINOv2."""
    from graphspar3d.musep.perception.extent_utils import extent_profile_hint, shape_from_extent

    weights: Dict[str, float] = {"mask": 0.35, "extent": 0.25, "pointcloud": 0.40, "classifier": 0.0}
    if z_collapsed:
        weights = {"mask": 0.55, "extent": 0.10, "pointcloud": 0.35, "classifier": 0.0}
    if not mask_evidence:
        extra = weights["mask"]
        weights["extent"] += extra * 0.45
        weights["pointcloud"] += extra * 0.55
        weights["mask"] = 0.0

    profile_hint = extent_profile_hint(extent) if not z_collapsed else None

    circ_shape = None
    if mask_evidence and mask_evidence.get("top_face") == "circular":
        circ_shape = disambiguate_circular_top(extent)
    pc_conflict_shape = circ_shape or profile_hint
    if pc_conflict_shape and geom_pc_probs:
        pc_top = max(geom_pc_probs, key=geom_pc_probs.get)
        if pc_top != pc_conflict_shape and float(geom_pc_probs.get(pc_top, 0.0)) > 0.50:
            shed = weights["pointcloud"] * 0.55
            weights["pointcloud"] -= shed
            target = "mask" if mask_evidence else "extent"
            weights[target] += shed

    if classifier_uncertain and clf_probs:
        weights["classifier"] = 0.18
        scale = 1.0 - weights["classifier"]
        for key in ("mask", "extent", "pointcloud"):
            weights[key] *= scale

    acc = {s: 0.0 for s in CLEVR_SHAPES}

    if mask_evidence:
        top_face = mask_evidence.get("top_face", "ambiguous")
        mask_probs = dict(mask_evidence.get("shape_probs", {}))
        if top_face == "circular" and circ_shape:
            boost = 0.38 * float(mask_evidence.get("confidence", 0.5))
            mask_probs[circ_shape] = mask_probs.get(circ_shape, 0.0) + boost
            other = "sphere" if circ_shape == "cylinder" else "cylinder"
            mask_probs[other] = max(0.05, mask_probs.get(other, 0.0) - boost * 0.35)
            total = sum(mask_probs.values()) + 1e-8
            mask_probs = {s: mask_probs.get(s, 0.0) / total for s in CLEVR_SHAPES}
        for s in CLEVR_SHAPES:
            acc[s] += weights["mask"] * float(mask_probs.get(s, 0.0))

    extent_shape = shape_from_extent(extent)
    if profile_hint and extent_shape and profile_hint != extent_shape:
        extent_shape = profile_hint
    elif profile_hint and not extent_shape:
        extent_shape = profile_hint

    if extent_shape and not z_collapsed:
        extent_probs = {s: 0.1 for s in CLEVR_SHAPES}
        extent_probs[extent_shape] = 0.7
        z_xy = z_xy_axis_ratio(extent)
        if extent_shape == "cylinder":
            extent_probs["cylinder"] = min(0.9, 0.62 if profile_hint == "cylinder" else 0.55 + 0.2 * z_xy)
        for s in CLEVR_SHAPES:
            acc[s] += weights["extent"] * extent_probs[s]
    elif not z_collapsed:
        for s in CLEVR_SHAPES:
            acc[s] += weights["extent"] * (1.0 / 3.0)

    if geom_pc_probs:
        pc = _normalize_probs(geom_pc_probs)
        pc_weight = weights["pointcloud"] * (0.5 + 0.5 * min(1.0, geometry_reliability))
        for s in CLEVR_SHAPES:
            acc[s] += pc_weight * pc[s]
    else:
        for s in CLEVR_SHAPES:
            acc[s] += weights["pointcloud"] * (1.0 / 3.0)

    if weights["classifier"] > 0 and clf_probs:
        clf = _normalize_probs(clf_probs)
        for s in CLEVR_SHAPES:
            acc[s] += weights["classifier"] * clf[s]

    if (
        classifier_uncertain
        and profile_hint
        and clf_probs
        and float(clf_probs.get(profile_hint, 0.0)) >= 0.38
    ):
        acc[profile_hint] += 0.12

    return _normalize_probs(acc)


def _normalize_probs(probs: Dict[str, float]) -> Dict[str, float]:
    total = sum(float(probs.get(s, 0.0)) for s in CLEVR_SHAPES) + 1e-8
    return {s: round(float(probs.get(s, 0.0)) / total, 4) for s in CLEVR_SHAPES}
