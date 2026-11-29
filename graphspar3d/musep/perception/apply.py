"""Apply perception refinements to attribute list after VGGT lifting."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from graphspar3d.musep.perception.crop_hygiene import load_mask_bool, top2_margin as crop_top2_margin
from graphspar3d.musep.perception.extent_utils import geometry_shape_from_extent, is_z_collapsed, z_xy_axis_ratio, z_xy_ratio
from graphspar3d.musep.perception.fusion import decide_shape, normalize_probs
from graphspar3d.musep.perception.geometry_shape import classify_shape_from_pointcloud
from graphspar3d.musep.perception.mask_shape import analyze_mask_shape
from graphspar3d.musep.perception.pointcloud import extract_object_points
from graphspar3d.musep.perception.shape_thresholds import load_shape_thresholds
from graphspar3d.musep.perception.size_score import estimate_size_from_3d_extent, lateral_metric_size

logger = logging.getLogger(__name__)


def resolve_classifier_inputs(
    attr: dict,
    *,
    shape_debug_by_id: Dict[str, dict] | None = None,
    masks_by_id: Dict[str, dict] | None = None,
) -> dict:
    """
    Build classifier-first attribute dict for perception re-apply.

    Prefer stored classifier probabilities on the attribute record (correct after
    node renumber). shape_debug.json uses pre-renumber SAM ids and must not be
    joined by id alone when obj_00 was removed by background filter.
    """
    pre = dict(attr)
    fusion = attr.get("fusion_trace") or {}
    probs = attr.get("classifier_shape_probabilities") or attr.get("shape_probabilities")
    clf_shape = attr.get("classifier_shape") or fusion.get("classifier_shape")
    margin = attr.get("top2_margin")
    if margin is None and fusion.get("classifier_margin") is not None:
        margin = float(fusion["classifier_margin"])

    if probs and clf_shape:
        pre["shape_probabilities"] = dict(probs)
        pre["classifier_shape"] = str(clf_shape).lower()
        pre["shape"] = pre["classifier_shape"]
        pre["shape_confidence"] = float(
            fusion.get("classifier_confidence") or max(probs.values())
        )
        pre["top2_margin"] = float(margin if margin is not None else 0.0)
        pre["shape_source"] = "clevr_dinov2"
        return pre

    oid = attr.get("id", "")
    debug = (shape_debug_by_id or {}).get(oid)
    if debug:
        pre["shape"] = debug.get("shape_prediction", attr.get("shape"))
        pre["shape_confidence"] = debug.get("shape_confidence", attr.get("shape_confidence", 0.33))
        pre["shape_probabilities"] = debug.get("shape_probabilities", attr.get("shape_probabilities"))
        pre["shape_source"] = debug.get("shape_source", "clevr_dinov2")
        pre["classifier_shape"] = pre["shape"]
        return pre

    if masks_by_id and shape_debug_by_id:
        mask_meta = masks_by_id.get(oid, {})
        area = int(mask_meta.get("mask_area", mask_meta.get("area", 0)) or 0)
        if area > 0:
            best_id = None
            best_delta = None
            for sid, sentry in shape_debug_by_id.items():
                s_area = int(sentry.get("mask_area", 0) or 0)
                if s_area <= 0:
                    sm = masks_by_id.get(sid, {})
                    s_area = int(sm.get("mask_area", sm.get("area", 0)) or 0)
                delta = abs(s_area - area)
                if best_delta is None or delta < best_delta:
                    best_delta = delta
                    best_id = sid
            if best_id and best_delta is not None and best_delta <= max(50, area * 0.05):
                debug = shape_debug_by_id[best_id]
                pre["shape"] = debug.get("shape_prediction", attr.get("shape"))
                pre["shape_confidence"] = debug.get("shape_confidence", 0.33)
                pre["shape_probabilities"] = debug.get("shape_probabilities")
                pre["shape_source"] = debug.get("shape_source", "clevr_dinov2")
                pre["classifier_shape"] = pre["shape"]
                return pre

    return pre


def apply_perception_refinement(
    attributes: List[dict],
    objects_3d: Dict[str, dict],
    masks_by_id: Dict[str, dict],
    point_map: np.ndarray,
    image_size: Tuple[int, int],
    masks_dir: Path,
    perception_cfg: dict,
) -> Tuple[List[dict], List[dict]]:
    """
    Refine shape (ordered arbitration) and size confidence.

    Returns (refined_attributes, before_after_rows for logging).
    """
    use_geom = bool(perception_cfg.get("use_geometry_shape", True))
    use_size = bool(perception_cfg.get("use_size_estimator", True))
    thresholds = load_shape_thresholds()

    scene_extents = [o.get("extent", [0, 0, 0]) for o in objects_3d.values()]
    size_cfg = perception_cfg.get("size_estimation", {})
    scene_lateral_metrics = [
        lateral_metric_size(objects_3d.get(oid, {}).get("extent", [0, 0, 0]))
        for oid in objects_3d
    ]

    before_after: List[dict] = []
    refined: List[dict] = []

    for attr in attributes:
        obj_id = attr["id"]
        obj3d = objects_3d.get(obj_id, {})
        extent = obj3d.get("extent", [0, 0, 0])
        geo_rel = float(obj3d.get("geometry_reliability", 0.0))
        depth_std = float(obj3d.get("depth_std", 0.0))
        num_points = int(obj3d.get("num_points", 0))

        before_shape = attr.get("shape", "cube")
        before_conf = float(attr.get("shape_confidence", 0.33))
        before_source = attr.get("shape_source", "dinov2")

        updated = copy.deepcopy(attr)
        classifier_probs = normalize_probs(attr.get("shape_probabilities"))
        clf_margin = float(attr.get("top2_margin", crop_top2_margin(classifier_probs)))
        extent_geom_shape, _ = geometry_shape_from_extent(extent, thresholds)
        z_collapsed = is_z_collapsed(extent, depth_std, geo_rel, thresholds=thresholds)

        geom_shape, geom_conf, geom_probs = before_shape, 0.33, classifier_probs
        mask_evidence = None
        mask_meta = masks_by_id.get(obj_id, {})
        mask_path = masks_dir / mask_meta.get("mask_path", f"masks/{obj_id}_mask.png")
        if mask_path.exists():
            mask_full = load_mask_bool(mask_path, image_size)
            mask_evidence = analyze_mask_shape(mask_full)
            if use_geom:
                pts = extract_object_points(point_map, mask_path, image_size)
                geom_shape, geom_conf, geom_probs = classify_shape_from_pointcloud(pts, extent)
        elif use_geom:
            logger.warning("  %s: mask missing for geometry shape — extent fallback", obj_id)

        shape, shape_conf, shape_reliable, source, probs, fusion_trace = decide_shape(
            classifier_probs,
            extent,
            geo_rel,
            thresholds=thresholds,
            mask_evidence=mask_evidence,
            geom_pc_probs=geom_probs if use_geom else None,
            depth_std=depth_std,
        )
        fusion_trace["geometry_shape_pc"] = geom_shape
        fusion_trace["num_points"] = num_points

        updated["geometry_hint"] = {"shape": geom_shape, "confidence": geom_conf}
        updated["geometry_shape_probabilities"] = geom_probs
        updated["geometry_reliability"] = geo_rel
        updated["classifier_shape_probabilities"] = classifier_probs
        updated["top2_margin"] = clf_margin
        updated["z_xy_ratio"] = z_xy_ratio(extent)
        updated["z_xy_axis"] = z_xy_axis_ratio(extent)
        updated["z_collapsed"] = z_collapsed
        updated["shape"] = shape
        updated["shape_confidence"] = shape_conf
        updated["shape_probabilities"] = probs
        updated["shape_source"] = source
        updated["shape_reliable"] = shape_reliable
        updated["classifier_shape"] = fusion_trace.get("classifier_shape", before_shape)
        updated["geometry_shape"] = fusion_trace.get("geometry_shape_extent", geom_shape)
        updated["fused_shape"] = shape
        updated["fusion_trace"] = fusion_trace

        from graphspar3d.musep.perception.shape_cylinder_guard import apply_cylinder_confusion_guard
        guarded_shape, guarded_conf, guarded_source, guarded_probs, guard_trace = (
            apply_cylinder_confusion_guard(
                updated.get("shape", shape),
                float(updated.get("shape_confidence", shape_conf)),
                updated.get("shape_source", source),
                updated.get("shape_probabilities", probs),
                extent=extent,
                mask_evidence=mask_evidence,
                classifier_shape=str(updated.get("classifier_shape", before_shape)),
                classifier_margin=clf_margin,
                thresholds=thresholds,
            )
        )
        if guard_trace.get("guard_applied"):
            updated["shape"] = guarded_shape
            updated["shape_confidence"] = guarded_conf
            updated["shape_source"] = guarded_source
            updated["shape_probabilities"] = guarded_probs
            updated["fused_shape"] = guarded_shape
            fusion_trace["cylinder_guard"] = guard_trace
            color = updated.get("color", "unknown")
            updated["object_name"] = f"{updated.get('size', 'large')} {color} {guarded_shape}"

        mask_area = int(mask_meta.get("mask_area", mask_meta.get("area", 0)))
        size, size_conf = estimate_size_from_3d_extent(
            extent,
            scene_lateral_metrics,
            size_boundary=size_cfg.get("size_boundary"),
            size_reference_median=size_cfg.get("size_reference_median"),
            cluster_mode=str(size_cfg.get("cluster_mode", "hybrid")),
            scene_median_ratio=float(size_cfg.get("scene_median_ratio", 0.75)),
            min_cluster_gap=float(size_cfg.get("min_cluster_gap", 0.35)),
        )
        updated["size"] = size
        updated["size_prediction"] = size
        updated["size_confidence"] = size_conf
        updated["size_source"] = "metric_3d_lateral"
        updated["size_lateral_metric"] = lateral_metric_size(extent)
        updated["size_mask_area"] = mask_area
        color = updated.get("color", "unknown")
        final_shape = str(updated.get("shape", shape))
        updated["object_name"] = f"{size} {color} {final_shape}"

        conf = updated.get("confidence", {})
        if isinstance(conf, (int, float)):
            conf = {"overall": float(conf)}
        conf = dict(conf)
        conf["shape"] = float(updated.get("shape_confidence", before_conf))
        if use_size:
            conf["size"] = float(updated.get("size_confidence", size_conf))
        else:
            conf["size"] = 0.9 if size in ("small", "large") else 0.5
        updated["confidence"] = conf

        before_after.append({
            "id": obj_id,
            "before_shape": before_shape,
            "before_conf": before_conf,
            "before_source": before_source,
            "after_shape": updated.get("shape"),
            "after_conf": updated.get("shape_confidence"),
            "after_source": updated.get("shape_source"),
            "classifier_shape": updated.get("classifier_shape"),
            "geometry_shape": updated.get("geometry_shape"),
            "fused_shape": updated.get("fused_shape"),
            "shape_reliable": updated.get("shape_reliable"),
            "geometry_hint": geom_shape,
            "geometry_conf": geom_conf,
            "fusion_trace": fusion_trace,
        })
        refined.append(updated)

    return refined, before_after


def log_before_after_table(rows: List[dict]) -> None:
    """Print per-object shape before/after table."""
    if not rows:
        return
    logger.info("Perception shape refinement (before → after):")
    logger.info("%-8s %-10s %6s  →  %-10s %6s  reliable  decision",
                "id", "before", "conf", "after", "conf")
    for r in rows:
        decision = (r.get("fusion_trace") or {}).get("decision", "?")
        logger.info(
            "%-8s %-10s %6.3f  →  %-10s %6.3f  %-5s  %s",
            r["id"],
            r["before_shape"],
            r["before_conf"],
            r["after_shape"],
            r["after_conf"],
            r.get("shape_reliable", "?"),
            decision,
        )
