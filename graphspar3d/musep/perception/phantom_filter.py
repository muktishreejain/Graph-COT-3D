"""Selective harmful-phantom suppression (inference-only)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from graphspar3d.musep.perception.background_filter import extract_background_features

logger = logging.getLogger(__name__)


@dataclass
class PhantomFilterConfig:
    enabled: bool = True
    max_area_frac: float = 0.025
    max_compactness: float = 0.68
    max_bbox_coverage: float = 0.035
    max_sam_score: float = 0.92
    max_geometry_reliability: float = 0.87
    min_neighbor_count: int = 0
    neighbor_dist_px: float = 150.0


def _bbox_centroid(bbox: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def estimate_neighbor_count(
    obj_id: str,
    objects_3d: Dict[str, dict],
    masks_by_id: Dict[str, dict],
    *,
    neighbor_dist_px: float,
) -> int:
    """Spatial neighbor proxy for pre-graph harmful-phantom degree signal."""
    meta = masks_by_id.get(obj_id, {})
    bb = meta.get("bbox") or objects_3d.get(obj_id, {}).get("bbox")
    if not bb:
        return 0
    cx, cy = _bbox_centroid(bb)
    count = 0
    for oid, other in masks_by_id.items():
        if oid == obj_id:
            continue
        obb = other.get("bbox") or objects_3d.get(oid, {}).get("bbox")
        if not obb:
            continue
        ox, oy = _bbox_centroid(obb)
        if float(np.hypot(cx - ox, cy - oy)) <= neighbor_dist_px:
            count += 1
    return count


def is_harmful_phantom(
    features: dict,
    *,
    neighbor_count: int,
    cfg: PhantomFilterConfig,
) -> Tuple[bool, str]:
    if not features:
        return False, ""
    area_frac = float(features.get("area_frac", 1.0))
    compactness = float(features.get("compactness", 1.0))
    bbox_coverage = float(features.get("bbox_coverage", 1.0))
    sam_score = float(features.get("sam_score", features.get("confidence", 1.0)))
    geometry_reliability = float(features.get("geometry_reliability", 1.0))

    if area_frac >= cfg.max_area_frac:
        return False, ""
    if compactness >= cfg.max_compactness:
        return False, ""
    if bbox_coverage >= cfg.max_bbox_coverage:
        return False, ""
    if sam_score > cfg.max_sam_score:
        return False, ""
    if geometry_reliability > cfg.max_geometry_reliability:
        return False, ""
    if cfg.min_neighbor_count > 0 and neighbor_count < cfg.min_neighbor_count:
        return False, ""

    return True, "small_low_compact_tight_bbox_low_sam"


def reject_harmful_phantoms(
    objects_3d: Dict[str, dict],
    attributes: List[dict],
    masks_by_id: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    *,
    image_size: Tuple[int, int],
    cfg: Optional[PhantomFilterConfig] = None,
) -> Tuple[Dict[str, dict], List[dict], dict]:
    cfg = cfg or PhantomFilterConfig()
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
        mmeta = masks_by_id.get(oid, {})
        feat["sam_score"] = float(mmeta.get("sam_score", feat.get("geometry_reliability", 0.5)))
        feat["geometry_reliability"] = float(objects_3d.get(oid, {}).get("geometry_reliability", 0.5))
        neighbors = estimate_neighbor_count(
            oid, objects_3d, masks_by_id, neighbor_dist_px=cfg.neighbor_dist_px,
        )
        feat["neighbor_count"] = neighbors
        reject, reason = is_harmful_phantom(feat, neighbor_count=neighbors, cfg=cfg)
        if reject:
            remove.add(oid)
            removed_detail.append({"id": oid, "reason": reason, **feat})
            logger.info(
                "[phantom_filter] rejected %s (%s area=%.4f compact=%.3f neighbors=%d)",
                oid, reason, feat.get("area_frac", 0), feat.get("compactness", 0), neighbors,
            )

    filtered_objects = {k: v for k, v in objects_3d.items() if k not in remove}
    filtered_attrs = [a for a in attributes if a["id"] not in remove]
    report = {
        "enabled": True,
        "nodes_before": len(objects_3d),
        "nodes_after": len(filtered_objects),
        "removed_count": len(remove),
        "removed_ids": sorted(remove),
        "removed_objects": removed_detail,
        "config": {
            "max_area_frac": cfg.max_area_frac,
            "max_compactness": cfg.max_compactness,
            "max_bbox_coverage": cfg.max_bbox_coverage,
            "max_sam_score": cfg.max_sam_score,
            "max_geometry_reliability": cfg.max_geometry_reliability,
            "min_neighbor_count": cfg.min_neighbor_count,
            "neighbor_dist_px": cfg.neighbor_dist_px,
        },
    }
    return filtered_objects, filtered_attrs, report
