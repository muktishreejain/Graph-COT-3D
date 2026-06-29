"""
Canonical object identity across Phase-1 stages.

Every stage must share the same object IDs (obj_00 …). Semantic labels come
from Stage 3 attributes; Florence-2 labels are proposal-only metadata.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

logger = logging.getLogger(__name__)


class IdentityValidationError(ValueError):
    """Raised when object IDs diverge between pipeline stages."""


def _ids_from_detections(detections: Sequence[dict]) -> Set[str]:
    return {d["id"] for d in detections if "id" in d}


def _ids_from_masks(masks: Sequence[dict]) -> Set[str]:
    return {m["id"] for m in masks if "id" in m}


def _ids_from_attributes(objects: Sequence[dict]) -> Set[str]:
    return {o["id"] for o in objects if "id" in o}


def validate_identity_chain(
    detections: Sequence[dict],
    masks: Sequence[dict],
    attributes: Sequence[dict],
    objects_3d: Optional[Dict[str, dict]] = None,
) -> Set[str]:
    """
    Assert identical object ID sets across stages.

    Returns:
        Canonical sorted ID set.

    Raises:
        IdentityValidationError: on mismatch.
    """
    ids_det = _ids_from_detections(detections)
    ids_mask = _ids_from_masks(masks)
    ids_attr = _ids_from_attributes(attributes)

    canonical = ids_mask or ids_det or ids_attr
    if not canonical:
        raise IdentityValidationError("No object IDs found across stages.")

    if ids_det and ids_det != ids_mask:
        raise IdentityValidationError(
            f"Detection/mask ID mismatch: only_in_det={ids_det - ids_mask}, "
            f"only_in_masks={ids_mask - ids_det}"
        )
    if ids_attr and ids_mask and ids_mask != ids_attr:
        raise IdentityValidationError(
            f"Mask/attribute ID mismatch: only_in_masks={ids_mask - ids_attr}, "
            f"only_in_attr={ids_attr - ids_mask}"
        )
    if objects_3d is not None:
        ids_3d = set(objects_3d.keys())
        if ids_mask and ids_mask != ids_3d:
            raise IdentityValidationError(
                f"Mask/3D ID mismatch: only_in_masks={ids_mask - ids_3d}, "
                f"only_in_3d={ids_3d - ids_mask}"
            )
    return canonical


def disambiguate_object_names(attributes: List[dict]) -> List[dict]:
    """
    Flag duplicate ``object_name`` values so referential questions can distinguish them.
    """
    from collections import Counter

    names = [a.get("object_name", "") for a in attributes]
    counts = Counter(names)
    for attr in attributes:
        name = attr.get("object_name", "")
        attr["is_unique_referent"] = counts[name] == 1
        if counts[name] > 1:
            attr["object_name"] = f"{name} ({attr['id']})"
    return attributes


def build_object_registry(
    detections: Sequence[dict],
    masks: Sequence[dict],
    attributes: Sequence[dict],
    objects_3d: Optional[Dict[str, dict]] = None,
) -> dict:
    """
    Build canonical object registry binding IDs across all stages.
    """
    ids = validate_identity_chain(detections, masks, attributes, objects_3d)
    det_by_id = {d["id"]: d for d in detections}
    mask_by_id = {m["id"]: m for m in masks}
    attr_by_id = {a["id"]: a for a in attributes}

    objects: List[dict] = []
    for obj_id in sorted(ids):
        det = det_by_id[obj_id]
        mask = mask_by_id[obj_id]
        attr = attr_by_id.get(obj_id, {})
        obj3d = (objects_3d or {}).get(obj_id, {})

        entry = {
            "id": obj_id,
            "object_name": attr.get("object_name", obj3d.get("label", "unknown")),
            "florence_label": det.get("florence_label", det.get("label", "object")),
            "bbox": det.get("bbox", mask.get("bbox")),
            "sam_score": mask.get("sam_score"),
            "shape": attr.get("shape"),
            "color": attr.get("color"),
            "material": attr.get("material"),
            "size": attr.get("size"),
            "num_points": obj3d.get("num_points"),
            "centroid": obj3d.get("centroid"),
        }
        objects.append(entry)

    return {
        "num_objects": len(objects),
        "objects": objects,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def save_object_registry(registry: dict, output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "object_registry.json"
    with open(path, "w") as f:
        json.dump(registry, f, indent=2)
    logger.info("  Saved canonical registry → %s", path)
    return path
