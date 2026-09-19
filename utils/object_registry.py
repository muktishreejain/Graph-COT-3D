"""Build object_registry.json for geometry + lifting stage."""

from __future__ import annotations

from typing import Dict, List, Optional


def build_object_registry(
    objects_3d: Dict[str, dict],
    attributes: List[dict],
    masks_by_id: Optional[Dict[str, dict]] = None,
) -> dict:
    """Canonical object registry merging semantics, geometry, and mask signals."""
    masks_by_id = masks_by_id or {}
    attr_by_id = {a["id"]: a for a in attributes}
    entries = {}
    for oid, obj in objects_3d.items():
        attr = attr_by_id.get(oid, {})
        mask = masks_by_id.get(oid, {})
        conf = attr.get("confidence", {})
        if isinstance(conf, (int, float)):
            conf = {"overall": float(conf)}
        sam_score = float(mask.get("sam_score", 0.9))
        visibility = float(obj.get("visibility_estimate", mask.get("visibility", 1.0)))
        entries[oid] = {
            "id": oid,
            "object_name": attr.get("object_name", obj.get("label", oid)),
            "color": attr.get("color"),
            "shape": attr.get("shape"),
            "material": attr.get("material"),
            "size": attr.get("size"),
            "shape_source": attr.get("shape_source", "unknown"),
            "shape_reliable": attr.get("shape_reliable", True),
            "shape_confidence": attr.get("shape_confidence", conf.get("shape", 0.0)),
            "shape_probabilities": attr.get("shape_probabilities"),
            "centroid": obj.get("centroid"),
            "extent": obj.get("extent"),
            "visibility": round(visibility, 4),
            "num_points": obj.get("num_points", 0),
            "geometry_reliability": obj.get("geometry_reliability", 0.0),
            "bbox": obj.get("bbox", attr.get("bbox")),
            "confidence": {
                "color": conf.get("color", 0.0),
                "shape": attr.get("shape_confidence", conf.get("shape", 0.0)),
                "material": conf.get("material", 0.0),
                "size": conf.get("size", 0.0),
                "existence": round(0.4 * min(1.0, obj.get("num_points", 0) / 2000) + 0.6 * sam_score, 4),
                "geometry": obj.get("geometry_reliability", 0.0),
            },
        }
    return {"num_objects": len(entries), "objects": entries}
