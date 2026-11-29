"""Build run-level final_objects.json from registry + attributes."""

from __future__ import annotations

from typing import List


def build_final_objects(attributes: List[dict], registry: dict) -> dict:
    reg_by_id = registry.get("objects", {})
    objects = []
    for attr in attributes:
        oid = attr["id"]
        reg = reg_by_id.get(oid, {})
        objects.append({
            "id": oid,
            "object_name": attr.get("object_name", reg.get("object_name")),
            "color": attr.get("color"),
            "shape": attr.get("shape"),
            "material": attr.get("material"),
            "size": attr.get("size"),
            "shape_source": attr.get("shape_source"),
            "shape_reliable": attr.get("shape_reliable"),
            "shape_confidence": attr.get("shape_confidence"),
            "top2_margin": attr.get("top2_margin"),
            "centroid": reg.get("centroid"),
            "extent": reg.get("extent"),
            "visibility": reg.get("visibility"),
            "confidence": reg.get("confidence", attr.get("confidence")),
        })
    return {"num_objects": len(objects), "objects": objects}
