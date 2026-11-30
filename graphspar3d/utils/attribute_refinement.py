"""Refine **size** from VGGT geometry. Shape stays DINOv2-primary — never overwritten."""

from __future__ import annotations

from typing import Dict, List

from graphspar3d.musep.perception.size_score import estimate_size_from_3d_extent, lateral_metric_size
from graphspar3d.utils.geometry_shape import geometry_shape_hint


def refine_attributes_from_geometry(
    attributes: List[dict],
    objects_3d: Dict[str, dict],
    **_kwargs,
) -> List[dict]:
    """Update size and object_name; preserve DINOv2 shape predictions."""
    scene_lateral = [lateral_metric_size(o.get("extent", [0, 0, 0])) for o in objects_3d.values()]
    size_cfg = _kwargs.get("size_estimation", {})
    refined: List[dict] = []

    for attr in attributes:
        obj_id = attr["id"]
        obj3d = objects_3d.get(obj_id, {})
        extent = obj3d.get("extent")
        size, size_conf = estimate_size_from_3d_extent(
            extent or [0, 0, 0],
            scene_lateral,
            size_boundary=size_cfg.get("size_boundary"),
            size_reference_median=size_cfg.get("size_reference_median"),
            cluster_mode=str(size_cfg.get("cluster_mode", "hybrid")),
            scene_median_ratio=float(size_cfg.get("scene_median_ratio", 0.75)),
            min_cluster_gap=float(size_cfg.get("min_cluster_gap", 0.35)),
        )

        shape = attr.get("shape", "cube")
        shape_conf = float(attr.get("shape_confidence", 0.5))
        shape_probs = attr.get("shape_probabilities", {})
        shape_source = attr.get("shape_source", "dinov2")

        geo_shape, geo_conf = geometry_shape_hint(extent or [0, 0, 0])

        color = attr.get("color", "unknown")
        material = attr.get("material", "rubber")
        object_name = f"{size} {color} {shape}"

        conf = attr.get("confidence", {})
        if isinstance(conf, (int, float)):
            conf = {"overall": float(conf)}
        conf = dict(conf)
        conf["shape"] = shape_conf
        conf["size"] = float(size_conf)

        updated = dict(attr)
        updated["size"] = size
        updated["shape"] = shape
        updated["shape_confidence"] = shape_conf
        updated["shape_source"] = shape_source
        updated["object_name"] = object_name
        updated["size_source"] = "metric_3d_lateral"
        updated["size_confidence"] = size_conf
        if shape_probs:
            updated["shape_probabilities"] = shape_probs
        updated["geometry_hint"] = {"shape": geo_shape, "confidence": geo_conf}
        updated["geometry_reliability"] = obj3d.get("geometry_reliability", 0.0)
        updated["confidence"] = conf
        refined.append(updated)

    return refined
