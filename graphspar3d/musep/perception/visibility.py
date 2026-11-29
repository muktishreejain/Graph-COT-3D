"""Object visibility scoring from mask overlap and depth ordering."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from graphspar3d.utils.spatial_relations import mask_occlusion_score


def compute_visibility_scores(
    nodes: List[dict],
    object_masks: Dict[str, np.ndarray],
    *,
    occlusion_threshold: float = 0.15,
) -> Tuple[Dict[str, dict], dict]:
    """
    Per-node visibility from mask overlap + depth (never bbox-only).

    Returns (node_id -> visibility attrs, occlusion_report).
    """
    ids = [n["id"] for n in nodes]
    visibility: Dict[str, dict] = {}
    occlusion_pairs: List[dict] = []

    for nid in ids:
        visibility[nid] = {
            "visibility_score": 1.0,
            "fully_visible": True,
            "partially_visible": False,
            "heavily_occluded": False,
        }

    for i, id_a in enumerate(ids):
        mask_a = object_masks.get(id_a)
        if mask_a is None:
            continue
        node_a = next(n for n in nodes if n["id"] == id_a)
        az = float(node_a.get("z", node_a.get("centroid", [0, 0, 0])[2]))
        max_occ = 0.0
        for id_b in ids:
            if id_a == id_b:
                continue
            mask_b = object_masks.get(id_b)
            if mask_b is None:
                continue
            node_b = next(n for n in nodes if n["id"] == id_b)
            bz = float(node_b.get("z", node_b.get("centroid", [0, 0, 0])[2]))
            if bz >= az:
                continue
            occ = mask_occlusion_score(mask_a, mask_b, az, bz)
            if occ > occlusion_threshold:
                occlusion_pairs.append({
                    "occluded": id_a,
                    "occluder": id_b,
                    "occlusion_score": round(float(occ), 4),
                })
            max_occ = max(max_occ, occ)
        vis = float(np.clip(1.0 - max_occ, 0.0, 1.0))
        visibility[id_a] = {
            "visibility_score": round(vis, 4),
            "fully_visible": vis >= 0.92,
            "partially_visible": 0.35 < vis < 0.92,
            "heavily_occluded": vis <= 0.35,
        }

    report = {
        "num_objects": len(ids),
        "occlusion_pairs": occlusion_pairs,
        "fully_visible_count": sum(1 for v in visibility.values() if v["fully_visible"]),
        "partially_visible_count": sum(1 for v in visibility.values() if v["partially_visible"]),
        "heavily_occluded_count": sum(1 for v in visibility.values() if v["heavily_occluded"]),
    }
    return visibility, report
