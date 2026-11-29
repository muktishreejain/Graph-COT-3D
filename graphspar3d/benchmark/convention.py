"""Camera / relation convention checks for CLEVR scene JSON vs scene-graph builder rules."""

from __future__ import annotations

import math
from typing import Dict, Tuple

from graphspar3d.psg3d.graph.scene_graph_builder import SceneGraphRelationConfig

# CLEVR renders are 320×480 (H×W); pixel_coords x is in [0, 480).
CLEVR_IMAGE_WIDTH = 480

REL_TO_CLEVR_KEY = {
    "left_of": "left",
    "right_of": "right",
    "front_of": "front",
    "behind": "behind",
}

_REL_TO_CLEVR_KEY = REL_TO_CLEVR_KEY


def load_relation_config() -> SceneGraphRelationConfig:
    return SceneGraphRelationConfig()


def _pixel_x(obj: dict) -> float:
    return float(obj["pixel_coords"][0])


def _pixel_depth(obj: dict) -> float:
    return float(obj["pixel_coords"][2])


def _pixel_radius(obj: dict) -> float:
    return float(obj["pixel_coords"][2])


def _lateral_delta_norm(src_obj: dict, tgt_obj: dict) -> float:
    return (_pixel_x(tgt_obj) - _pixel_x(src_obj)) / CLEVR_IMAGE_WIDTH


def _depth_delta(src_obj: dict, tgt_obj: dict) -> float:
    return _pixel_depth(tgt_obj) - _pixel_depth(src_obj)


def relation_from_clevr_relationships(scene: dict, src: int, tgt: int, relation: str) -> bool:
    """(a) CLEVR ``relationships`` adjacency lists: *tgt* bears *relation* w.r.t. *src*."""
    if relation == "occludes":
        raise ValueError("occludes is not represented in CLEVR relationships lists")
    key = _REL_TO_CLEVR_KEY.get(relation)
    if key is None:
        raise ValueError(f"Unknown relation: {relation}")
    rels = scene.get("relationships", {})
    if key not in rels:
        raise KeyError(f"Scene missing relationships.{key}")
    return tgt in rels[key][src]


def _directional_delta(scene: dict, src: int, tgt: int, axis: str) -> float:
    """Signed offset from *src* to *tgt* along CLEVR camera axis (left/right/front/behind)."""
    d = scene["directions"][axis]
    oa = scene["objects"][src]["3d_coords"]
    ob = scene["objects"][tgt]["3d_coords"]
    return sum((ob[k] - oa[k]) * d[k] for k in range(3))


def relation_from_pixel_convention(
    scene: dict,
    src: int,
    tgt: int,
    relation: str,
    cfg: SceneGraphRelationConfig | None = None,
    *,
    verify_mode: bool = False,
) -> bool:
    """
    (b) Scene-graph builder convention mapped onto CLEVR scene JSON:
    lateral relations via camera ``directions`` on ``3d_coords`` (+right / +left);
    depth relations via ``pixel_coords`` depth (smaller = closer / front).
    """
    cfg = cfg or load_relation_config()
    objs = scene["objects"]
    a, b = objs[src], objs[tgt]
    lat = _lateral_delta_norm(a, b)
    dep = _depth_delta(a, b)

    if verify_mode:
        dep_thresh = 0.0
    else:
        dep_thresh = cfg.depth_threshold

    if relation == "right_of":
        return _directional_delta(scene, src, tgt, "right") > 0
    if relation == "left_of":
        return _directional_delta(scene, src, tgt, "left") > 0
    if relation == "front_of":
        if verify_mode:
            return _pixel_depth(b) < _pixel_depth(a)
        return dep < -dep_thresh
    if relation == "behind":
        if verify_mode:
            return _pixel_depth(b) > _pixel_depth(a)
        return dep > dep_thresh
    if relation == "occludes":
        if _pixel_depth(a) >= _pixel_depth(b):
            return False
        dist = math.hypot(
            float(a["pixel_coords"][0]) - float(b["pixel_coords"][0]),
            float(a["pixel_coords"][1]) - float(b["pixel_coords"][1]),
        )
        return dist < (_pixel_radius(a) + _pixel_radius(b))
    raise ValueError(f"Unknown relation: {relation}")


def compare_relation_sources(
    scene: dict,
    src: int,
    tgt: int,
    relation: str,
    cfg: SceneGraphRelationConfig | None = None,
) -> Tuple[bool, bool, bool]:
    """Return (clevr_relationships, pixel_builder, agree)."""
    cfg = cfg or load_relation_config()
    a = relation_from_clevr_relationships(scene, src, tgt, relation)
    b = relation_from_pixel_convention(scene, src, tgt, relation, cfg)
    return a, b, a == b
