"""Cylinder vs cube/sphere confusion guard — only when classifier is uncertain."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from graphspar3d.musep.perception.extent_utils import extent_profile_hint, z_xy_axis_ratio
from graphspar3d.musep.perception.mask_shape import disambiguate_circular_top
from graphspar3d.musep.perception.shape_thresholds import ShapeGeometryThresholds, load_shape_thresholds

CLEVR_SHAPES = ("cube", "sphere", "cylinder")

_STRONG_SOURCES = frozenset({"classifier_strong", "classifier_geometry_fusion"})


def apply_cylinder_confusion_guard(
    shape: str,
    shape_conf: float,
    source: str,
    probs: Dict[str, float],
    *,
    extent: Sequence[float],
    mask_evidence: Optional[dict] = None,
    classifier_shape: str = "",
    classifier_margin: float = 1.0,
    thresholds: ShapeGeometryThresholds | None = None,
) -> Tuple[str, float, str, Dict[str, float], dict]:
    """
    Post-fusion correction for cube/sphere↔cylinder confusion.

    Only runs when the DINOv2 head is uncertain (low margin). Never overrides
    classifier_strong or high-margin classifier decisions.
    """
    thresholds = thresholds or load_shape_thresholds()
    trace: dict = {"guard_applied": False}
    clf = (classifier_shape or shape).lower()
    rect = float(mask_evidence.get("rectangularity", 0.0)) if mask_evidence else 0.0
    circ = float(mask_evidence.get("circularity", 0.0)) if mask_evidence else 0.0
    aspect = float(mask_evidence.get("box_aspect", 1.0)) if mask_evidence else 1.0
    z_xy = z_xy_axis_ratio(extent)
    profile = extent_profile_hint(extent)

    trace.update({
        "rectangularity": rect,
        "circularity": circ,
        "box_aspect": aspect,
        "z_xy_axis": z_xy,
        "extent_profile": profile,
        "classifier_margin": round(float(classifier_margin), 4),
        "fusion_source": source,
    })

    out_shape, out_conf, out_source, out_probs = shape, shape_conf, source, dict(probs)

    # Trust confident classifier — guard caused 83% spurious relabeling at 14% accuracy.
    if source in _STRONG_SOURCES:
        trace["guard_skipped"] = "fusion_strong"
        return out_shape, out_conf, out_source, out_probs, trace
    if float(classifier_margin) >= thresholds.strong_classifier_margin:
        trace["guard_skipped"] = "classifier_margin_high"
        return out_shape, out_conf, out_source, out_probs, trace
    if clf == out_shape.lower() and float(classifier_margin) >= thresholds.reliable_margin:
        trace["guard_skipped"] = "classifier_agrees_reliable"
        return out_shape, out_conf, out_source, out_probs, trace

    # cube mistaken as cylinder: strong rectangular top + low depth elongation
    if out_shape == "cylinder" and rect >= 0.78 and aspect >= 0.65:
        if profile != "cylinder" or z_xy < thresholds.cylinder_min_z_xy:
            out_shape = "cube"
            out_conf = max(out_conf, 0.62)
            out_source = "cylinder_guard_cube"
            out_probs = {s: 0.1 for s in CLEVR_SHAPES}
            out_probs["cube"] = 0.7
            trace["guard_applied"] = True
            trace["guard_reason"] = "rectangular_top_not_cylinder"

    # sphere/cube mistaken — circular top + elongated depth → cylinder
    elif out_shape in ("cube", "sphere") and circ >= 0.72:
        circ_shape = disambiguate_circular_top(extent) if mask_evidence else None
        if circ_shape == "cylinder" or (profile == "cylinder" and z_xy >= thresholds.cylinder_min_z_xy):
            out_shape = "cylinder"
            out_conf = max(out_conf, 0.58)
            out_source = "cylinder_guard_promote"
            out_probs = {s: 0.1 for s in CLEVR_SHAPES}
            out_probs["cylinder"] = 0.68
            trace["guard_applied"] = True
            trace["guard_reason"] = "circular_top_depth_elongated"

    # classifier said cylinder but fusion picked cube/sphere — trust extent when uncertain
    elif clf == "cylinder" and out_shape != "cylinder" and profile == "cylinder" and z_xy >= thresholds.cylinder_min_z_xy:
        if circ >= 0.65 or (mask_evidence and mask_evidence.get("top_face") == "circular"):
            out_shape = "cylinder"
            out_conf = max(out_conf, 0.55)
            out_source = "cylinder_guard_extent"
            trace["guard_applied"] = True
            trace["guard_reason"] = "extent_profile_cylinder"

    return out_shape, out_conf, out_source, out_probs, trace
