"""Ordered shape arbitration: classifier vs geometry vs abstention."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence, Tuple

from graphspar3d.musep.perception.extent_utils import is_z_collapsed, shape_from_extent, z_xy_axis_ratio
from graphspar3d.musep.perception.mask_shape import combine_geometry_evidence
from graphspar3d.musep.perception.shape_thresholds import ShapeGeometryThresholds, load_shape_thresholds

logger = logging.getLogger(__name__)

CLEVR_SHAPES = ("cube", "sphere", "cylinder")


def normalize_probs(probs: Optional[Dict[str, float]]) -> Dict[str, float]:
    if not probs:
        return {s: round(1.0 / 3, 4) for s in CLEVR_SHAPES}
    total = sum(float(probs.get(s, 0.0)) for s in CLEVR_SHAPES) + 1e-8
    return {s: round(float(probs.get(s, 0.0)) / total, 4) for s in CLEVR_SHAPES}


def top2_margin(probs: Dict[str, float]) -> float:
    vals = sorted((float(probs.get(s, 0.0)) for s in CLEVR_SHAPES), reverse=True)
    return round(vals[0] - vals[1], 4) if len(vals) > 1 else 1.0


def compute_shape_reliable(
    margin: float,
    geometry_reliability: float,
    z_collapsed: bool,
    thresholds: ShapeGeometryThresholds | None = None,
) -> bool:
    """Joint gate: weak classifier can still be reliable when geometry is clean."""
    thresholds = thresholds or load_shape_thresholds()
    if margin >= thresholds.reliable_margin:
        return True
    return (
        margin >= thresholds.rescue_margin
        and geometry_reliability >= thresholds.min_geom_reliability_rescue
        and not z_collapsed
    )


def _blend_probs(
    clf_probs: Dict[str, float],
    geom_probs: Dict[str, float],
    clf_weight: float,
) -> Dict[str, float]:
    gw = 1.0 - clf_weight
    blended = {
        s: clf_weight * clf_probs.get(s, 0.0) + gw * geom_probs.get(s, 0.0)
        for s in CLEVR_SHAPES
    }
    return normalize_probs(blended)


def decide_shape(
    clf_probs: Dict[str, float],
    extent: Sequence[float],
    geometry_reliability: float,
    thresholds: ShapeGeometryThresholds | None = None,
    mask_evidence: Optional[dict] = None,
    geom_pc_probs: Optional[Dict[str, float]] = None,
    depth_std: float = 0.0,
) -> Tuple[str, float, bool, str, Dict[str, float], dict]:
    """
    Shape arbitration: DINOv2 primary; geometry correction only when uncertain.

    1. shape_confidence >= 0.80 and not ambiguous → classifier_strong
    2. Low confidence → fuse mask contour + extent + VGGT point cloud
       - agreement → classifier_geometry_fusion
       - geometry wins → geometry_override
       - both weak → abstained_low_confidence

    Returns (shape, confidence, shape_reliable, source, probs, trace).
    """
    thresholds = thresholds or load_shape_thresholds()
    probs = normalize_probs(clf_probs)
    sorted_shapes = sorted(probs, key=probs.get, reverse=True)
    clf_shape = sorted_shapes[0]
    clf_conf = float(probs[clf_shape])
    margin = top2_margin(probs)
    z_collapsed = is_z_collapsed(
        extent, depth_std=depth_std, geometry_reliability=geometry_reliability, thresholds=thresholds,
    )
    z_xy = z_xy_axis_ratio(extent)
    geom_extent_shape = shape_from_extent(extent, thresholds)

    trace: dict = {
        "classifier_shape": clf_shape,
        "classifier_confidence": round(clf_conf, 4),
        "classifier_margin": margin,
        "geometry_shape_extent": geom_extent_shape,
        "geometry_reliability": round(float(geometry_reliability), 4),
        "z_xy_axis": z_xy,
        "z_collapsed": z_collapsed,
    }
    if mask_evidence:
        trace["mask_top_face"] = mask_evidence.get("top_face")
        trace["mask_circularity"] = mask_evidence.get("circularity")
        trace["mask_rectangularity"] = mask_evidence.get("rectangularity")

    ambiguous = margin < thresholds.ambiguous_margin
    high_conf = clf_conf >= thresholds.strong_classifier_confidence

    # Step 2 — trust classifier when confidence is high and not ambiguous.
    if high_conf and not ambiguous:
        reliable = compute_shape_reliable(margin, geometry_reliability, z_collapsed, thresholds)
        trace["decision"] = "classifier_strong"
        return clf_shape, clf_conf, reliable, "classifier_strong", probs, trace

    # Step 3 — low/ambiguous classifier: geometry-assisted correction.
    # Blend classifier into geometry only when top-2 are genuinely close (e.g. cube vs cylinder).
    classifier_uncertain = clf_conf < thresholds.strong_classifier_confidence and ambiguous
    geom_probs = combine_geometry_evidence(
        mask_evidence,
        extent,
        geom_pc_probs,
        geometry_reliability,
        z_collapsed=z_collapsed,
        clf_probs=probs,
        classifier_uncertain=classifier_uncertain,
    )
    geom_shape = max(geom_probs, key=geom_probs.get)
    geom_conf = float(geom_probs[geom_shape])
    trace["geometry_fused_probs"] = geom_probs

    agree = geom_shape == clf_shape
    loose_geom = classifier_uncertain and clf_conf < thresholds.strong_classifier_confidence
    min_geom_conf = 0.42 if loose_geom else 0.50
    override_geom_conf = 0.42 if loose_geom else 0.52
    geom_trusted = (
        not z_collapsed
        and geom_conf >= min_geom_conf
        and (
            geometry_reliability >= thresholds.min_geom_reliability_override
            or (loose_geom and geometry_reliability >= 0.80)
        )
    )
    # When classifier is uncertain (<0.80), geometry can override without beating clf by a margin.
    geom_disagrees = geom_shape != clf_shape and geom_conf >= (0.40 if loose_geom else 0.48)
    if clf_conf >= thresholds.strong_classifier_confidence:
        geom_disagrees = geom_disagrees and geom_conf > clf_conf + 0.08

    if agree and geom_trusted:
        fused = _blend_probs(probs, geom_probs, clf_weight=0.45)
        fused_shape = max(fused, key=fused.get)
        fused_conf = float(fused[fused_shape])
        reliable = compute_shape_reliable(margin, geometry_reliability, z_collapsed, thresholds)
        trace["decision"] = "classifier_geometry_fusion"
        return fused_shape, round(fused_conf, 4), reliable, "classifier_geometry_fusion", fused, trace

    if geom_disagrees and geom_trusted and geom_conf >= override_geom_conf:
        reliable = compute_shape_reliable(margin, geometry_reliability, z_collapsed, thresholds)
        trace["decision"] = "geometry_override"
        trace["geometry_override_shape"] = geom_shape
        return geom_shape, round(geom_conf, 4), reliable, "geometry_override", geom_probs, trace

    if geom_trusted and geom_conf >= (0.48 if loose_geom else 0.55) and clf_conf < thresholds.strong_classifier_confidence:
        fused = _blend_probs(probs, geom_probs, clf_weight=0.35)
        fused_shape = max(fused, key=fused.get)
        fused_conf = float(fused[fused_shape])
        if fused_shape == clf_shape:
            reliable = compute_shape_reliable(margin, geometry_reliability, z_collapsed, thresholds)
            trace["decision"] = "classifier_geometry_fusion"
            return fused_shape, round(fused_conf, 4), reliable, "classifier_geometry_fusion", fused, trace
        if fused_conf >= 0.48:
            reliable = compute_shape_reliable(margin, geometry_reliability, z_collapsed, thresholds)
            trace["decision"] = "geometry_override"
            trace["geometry_override_shape"] = fused_shape
            return fused_shape, round(fused_conf, 4), reliable, "geometry_override", fused, trace

    abstain_probs = {s: round(1.0 / 3, 4) for s in CLEVR_SHAPES}
    honest_conf = round(max(margin, clf_conf * 0.5), 4)
    trace["decision"] = "abstained_low_confidence"
    trace["classifier_argmax"] = clf_shape
    logger.warning(
        "Shape abstention for low confidence — using classifier argmax %r (conf=%.3f, margin=%.3f)",
        clf_shape, clf_conf, margin,
    )
    return clf_shape, honest_conf, False, "abstained_low_confidence", abstain_probs, trace
