"""Build a scene graph from official CLEVR scene JSON (GT geometry + attributes)."""

from __future__ import annotations

import math
from typing import Dict, List

from graphspar3d.benchmark.convention import REL_TO_CLEVR_KEY as _REL_TO_CLEVR_KEY


def _pixel_center(obj: dict) -> tuple:
    px, py, _ = obj["pixel_coords"]
    return float(px), float(py)


def _pixel_depth(obj: dict) -> float:
    return float(obj["pixel_coords"][2])


def _spatial_edges_from_relationships(scene: dict) -> List[dict]:
    edges: List[dict] = []
    rels = scene.get("relationships", {})
    for rel, key in _REL_TO_CLEVR_KEY.items():
        for i, nbrs in enumerate(rels.get(key, [])):
            for j in nbrs:
                edges.append({
                    "source": f"obj_{j:02d}",
                    "target": f"obj_{i:02d}",
                    "relation": rel,
                    "confidence": 1.0,
                })
    return edges


def _occlusion_pairs_from_scene(scene: dict) -> List[tuple]:
    """
    Occlusion pairs (occluder_idx, occluded_idx) matching spatialquestions.json:

    - occluded is in CLEVR ``relationships.behind[occluder]``
    - occluder has smaller pixel depth (nearer camera)
    - occluded is the nearest behind neighbor by pixel-center distance
    """
    objs = scene["objects"]
    n = len(objs)
    behind = scene.get("relationships", {}).get("behind", [])
    pairs: List[tuple] = []
    for i in range(n):
        candidates = list(behind[i]) if i < len(behind) else []
        if not candidates:
            continue
        zi = _pixel_depth(objs[i])
        valid = [j for j in candidates if zi < _pixel_depth(objs[j])]
        if not valid:
            continue
        cxi, cyi = _pixel_center(objs[i])
        nearest = min(
            valid,
            key=lambda j: math.hypot(cxi - _pixel_center(objs[j])[0], cyi - _pixel_center(objs[j])[1]),
        )
        pairs.append((i, nearest))
    return pairs


def _occlusion_edges_from_scene(scene: dict) -> List[dict]:
    edges: List[dict] = []
    for occluder, occluded in _occlusion_pairs_from_scene(scene):
        edges.append({
            "source": f"obj_{occluded:02d}",
            "target": f"obj_{occluder:02d}",
            "relation": "occluded_by",
            "confidence": 1.0,
        })
        edges.append({
            "source": f"obj_{occluder:02d}",
            "target": f"obj_{occluded:02d}",
            "relation": "occludes",
            "confidence": 1.0,
        })
    return edges


def build_gt_scene_graph(scene: dict, *, include_occlusion: bool = True) -> dict:
    """Scene graph from CLEVR scene JSON for ceiling / gold-path evaluation."""
    nodes = []
    for i, o in enumerate(scene["objects"]):
        px, py, pz = o["pixel_coords"]
        nodes.append({
            "id": f"obj_{i:02d}",
            "label": f"{o['size']} {o['color']} {o['shape']}",
            "color": o["color"],
            "shape": o["shape"],
            "size": o["size"],
            "material": o["material"],
            "centroid": o["3d_coords"],
            "bbox": [
                float(px) - float(pz),
                float(py) - float(pz),
                float(px) + float(pz),
                float(py) + float(pz),
            ],
            "confidence": {"existence": 1.0},
        })
    edges = _spatial_edges_from_relationships(scene)
    if include_occlusion:
        edges.extend(_occlusion_edges_from_scene(scene))
    return {"nodes": nodes, "edges": edges}
