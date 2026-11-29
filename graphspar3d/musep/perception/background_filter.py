"""Inference-time background-fragment rejection before scene-graph construction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BackgroundFilterConfig:
    """Runtime-only thresholds (no GT)."""

    enabled: bool = True
    min_area_frac: float = 0.22
    max_geometry_reliability: float = 0.40
    min_depth_std: float = 0.06
    min_bbox_coverage: float = 0.18
    min_compactness: float = 0.0
    require_floor_contact: bool = True
    floor_cy_norm_min: float = 0.50


def extract_background_features(
    obj_id: str,
    *,
    objects_3d: Dict[str, dict],
    masks_by_id: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    image_area: int,
    img_h: int,
    img_w: int,
) -> dict:
    """Inference-time feature vector for background rejection."""
    mask = object_masks.get(obj_id)
    obj3d = objects_3d.get(obj_id, {})
    mmeta = masks_by_id.get(obj_id, {})
    if mask is None:
        return {}

    area = int(mask.sum())
    area_frac = area / max(image_area, 1)
    bbox = mmeta.get("bbox") or obj3d.get("bbox") or [0, 0, 1, 1]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bbox_area = max(x2 - x1, 1.0) * max(y2 - y1, 1.0)
    bbox_coverage = bbox_area / max(image_area, 1)

    ys, xs = np.where(mask)
    cy_norm = float(ys.mean()) / max(img_h, 1) if ys.size else 0.0
    touches_bottom = bool(np.any(mask[int(0.88 * img_h):, :])) if img_h > 0 else False

    from graphspar3d.benchmark.analysis.extra_node_analysis import _mask_compactness

    compactness = _mask_compactness(mask)
    geom = float(obj3d.get("geometry_reliability", 0.5))
    depth_std = float(obj3d.get("depth_std", 0.02))

    return {
        "object_id": obj_id,
        "mask_area": area,
        "area_frac": round(area_frac, 5),
        "bbox_coverage": round(bbox_coverage, 5),
        "geometry_reliability": round(geom, 4),
        "depth_std": round(depth_std, 4),
        "compactness": round(compactness, 4),
        "image_coverage": round(area_frac, 5),
        "cy_norm": round(cy_norm, 4),
        "touches_bottom": touches_bottom,
    }


def is_background_fragment(features: dict, cfg: BackgroundFilterConfig) -> Tuple[bool, str]:
    """Return (reject, reason) using runtime features only."""
    if not features:
        return False, ""

    area_frac = float(features.get("area_frac", 0))
    bbox_cov = float(features.get("bbox_coverage", 0))
    geom = float(features.get("geometry_reliability", 1.0))
    depth_std = float(features.get("depth_std", 0))
    compact = float(features.get("compactness", 1.0))
    cy_norm = float(features.get("cy_norm", 0))
    touches_bottom = bool(features.get("touches_bottom", False))

    floor_ok = (not cfg.require_floor_contact) or touches_bottom or cy_norm >= cfg.floor_cy_norm_min

    # Primary: giant floor-scale mask with failed geometry.
    if (
        area_frac >= cfg.min_area_frac
        and geom <= cfg.max_geometry_reliability
        and floor_ok
    ):
        return True, "large_area_low_geometry"

    # Secondary: huge bbox + unstable depth (failed floor plane lift).
    if (
        bbox_cov >= cfg.min_bbox_coverage
        and depth_std >= cfg.min_depth_std
        and geom <= cfg.max_geometry_reliability
        and floor_ok
    ):
        return True, "large_bbox_high_depth_std"

    return False, ""


def reject_background_fragments(
    objects_3d: Dict[str, dict],
    attributes: List[dict],
    masks_by_id: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    *,
    image_size: Tuple[int, int],
    cfg: Optional[BackgroundFilterConfig] = None,
) -> Tuple[Dict[str, dict], List[dict], dict]:
    """Remove background-fragment nodes before dedup / scene-graph build."""
    cfg = cfg or BackgroundFilterConfig()
    if not cfg.enabled:
        return objects_3d, attributes, {
            "enabled": False,
            "nodes_before": len(objects_3d),
            "nodes_after": len(objects_3d),
            "removed_count": 0,
            "removed_ids": [],
        }

    img_h, img_w = image_size
    image_area = img_h * img_w
    remove: Set[str] = set()
    removed_detail: List[dict] = []

    for oid in list(objects_3d.keys()):
        feat = extract_background_features(
            oid,
            objects_3d=objects_3d,
            masks_by_id=masks_by_id,
            object_masks=object_masks,
            image_area=image_area,
            img_h=img_h,
            img_w=img_w,
        )
        reject, reason = is_background_fragment(feat, cfg)
        if reject:
            remove.add(oid)
            removed_detail.append({"id": oid, "reason": reason, **feat})
            logger.info("[background_filter] rejected %s (%s area_frac=%.3f geom=%.3f)",
                        oid, reason, feat.get("area_frac", 0), feat.get("geometry_reliability", 0))

    filtered_objects = {k: v for k, v in objects_3d.items() if k not in remove}
    filtered_attrs = [a for a in attributes if a["id"] not in remove]
    n_before = len(objects_3d)
    n_after = len(filtered_objects)

    report = {
        "enabled": True,
        "nodes_before": n_before,
        "nodes_after": n_after,
        "removed_count": n_before - n_after,
        "removed_ids": sorted(remove),
        "removed_objects": removed_detail,
        "config": {
            "min_area_frac": cfg.min_area_frac,
            "max_geometry_reliability": cfg.max_geometry_reliability,
            "min_depth_std": cfg.min_depth_std,
            "min_bbox_coverage": cfg.min_bbox_coverage,
            "require_floor_contact": cfg.require_floor_contact,
        },
    }
    return filtered_objects, filtered_attrs, report
