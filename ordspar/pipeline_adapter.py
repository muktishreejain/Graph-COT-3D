"""
OrdSpaR — Pipeline Adapter
=============================
Bridges OrdSpaR (`ordspar/`) to the existing pipeline's on-disk artifacts:
builds `ObjectFeatureBundle`s from the `objects_3d.json` / `masks.json` /
`attributes.json` already produced by Stage04MaskProjection / Stage01Masks
/ Stage02Attributes, and converts a decoded scene-graph dict into the
`nx.MultiDiGraph` representation `pipeline/stage05_scene_graph.py`'s
downstream logic (visibility scoring, consistency validation, uncertainty
propagation, counterfactual report, `SceneGraphBuilder.to_dict()`
round-trip via `save_outputs`) already expects.

The only model invoked here is the frozen DINOv2 encoder
(`models/dinov2_encoder.py`) — SAM2 and VGGT have already run in earlier
pipeline stages and their outputs are read back from disk, not recomputed.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from PIL import Image

from models.dinov2_encoder import Dinov2Encoder
from ordspar.node_encoder import ObjectFeatureBundle

logger = logging.getLogger(__name__)


def _load_crop(obj_id: str, masks_dir: Path, mask_meta: dict) -> Optional[np.ndarray]:
    """`mask_meta['crop_path']` (set by Sam2AmgDiscovery) is relative to
    `masks_dir`, e.g. 'masks/crops/obj_0_crop.png'; fall back to that same
    fixed convention (used by `pipeline/stage05_scene_graph.py` today) if
    the metadata is missing."""
    crop_path_str = mask_meta.get("crop_path", "")
    crop_path = masks_dir / crop_path_str if crop_path_str else masks_dir / "masks" / "crops" / f"{obj_id}_crop.png"
    if not crop_path.exists():
        logger.warning("[OrdSpaR] crop image missing for %s (%s); using zero DINO feature", obj_id, crop_path)
        return None
    return np.array(Image.open(crop_path).convert("RGB"))


def build_object_feature_bundles(
    objects_3d: Dict[str, dict],
    masks_dir: Path,
    dinov2_encoder: Dinov2Encoder,
    mask_meta_by_id: Optional[Dict[str, dict]] = None,
) -> List[ObjectFeatureBundle]:
    """Build one `ObjectFeatureBundle` per object from an already-parsed
    `objects_3d.json`-style mapping (obj_id -> `Object3D.to_dict()`) — the
    same `Dict[str, dict]` shape `SceneGraphBuilder.build()` takes, and what
    `Stage04MaskProjection.save_outputs` actually writes under the
    "objects" key (a dict keyed by id, not a list). Use
    `load_object_feature_bundles` instead to read from disk.
    `dinov2_encoder` must already have `load_model()` called (frozen — no
    gradients, feature extraction only).

    Stage02's attribute classifier output (color/shape/material/size) is
    not read here: OrdSpaR predicts those itself via `AttributeHead`, so
    only geometry (`objects_3d.json`) and mask metadata (`masks.json`) —
    plus the DINO crop embedding — feed the node encoder.
    """
    masks_dir = Path(masks_dir)
    if mask_meta_by_id is None:
        mask_meta_by_id = {}
        masks_json_path = masks_dir / "masks.json"
        if masks_json_path.exists():
            with open(masks_json_path, encoding="utf-8") as f:
                mj = json.load(f)
            mask_meta_by_id = {m["id"]: m for m in mj.get("masks", [])}

    from utils.geometry_filter import existence_confidence

    bundles: List[ObjectFeatureBundle] = []
    for obj_id, obj in objects_3d.items():
        mask_meta = mask_meta_by_id.get(obj_id, {})
        crop = _load_crop(obj_id, masks_dir, mask_meta)
        dino_feature = (
            dinov2_encoder.encode_crop(crop)
            if crop is not None
            else np.zeros(dinov2_encoder.embed_dim, dtype=np.float32)
        )

        # Existence Head was intentionally removed (Stage 5) — reuse the
        # exact same frozen-perception heuristic the original builder uses,
        # rather than re-deriving a similar quantity here.
        detection_confidence = existence_confidence(
            int(obj.get("num_points", 0)),
            int(mask_meta.get("area", 0)),
            float(mask_meta.get("sam_score", 0.9)),
        )

        bundles.append(
            ObjectFeatureBundle.from_pipeline_outputs(
                obj, dino_feature, mask_meta=mask_meta, detection_confidence=detection_confidence,
            )
        )

    return bundles


def load_object_feature_bundles(
    objects_3d_json_path: Path,
    masks_dir: Path,
    dinov2_encoder: Dinov2Encoder,
) -> Tuple[List[ObjectFeatureBundle], Tuple[int, int]]:
    """Path-based convenience wrapper around `build_object_feature_bundles`:
    reads `objects_3d.json` and `masks.json` from disk itself.

    Returns:
        bundles: in `objects_3d.json` order.
        image_size: (width, height), from `masks.json`.
    """
    objects_3d_json_path = Path(objects_3d_json_path)
    masks_dir = Path(masks_dir)

    with open(objects_3d_json_path, encoding="utf-8") as f:
        objects_3d = json.load(f)["objects"]

    masks_json_path = masks_dir / "masks.json"
    mask_meta_by_id: Dict[str, dict] = {}
    image_size: Tuple[int, int] = (480, 320)
    if masks_json_path.exists():
        with open(masks_json_path, encoding="utf-8") as f:
            mj = json.load(f)
        mask_meta_by_id = {m["id"]: m for m in mj.get("masks", [])}
        image_size = tuple(mj.get("image_size", [480, 320]))

    bundles = build_object_feature_bundles(objects_3d, masks_dir, dinov2_encoder, mask_meta_by_id)
    return bundles, image_size


def dict_to_networkx(graph_dict: dict) -> nx.MultiDiGraph:
    """Scene-graph schema dict (`SymbolicDecoder.decode()` output) ->
    `nx.MultiDiGraph`, matching what `SceneGraphBuilder.build()` produces,
    so the rest of `Stage05SceneGraph.run()` can operate on it unmodified."""
    g = nx.MultiDiGraph()
    for node in graph_dict.get("nodes", []):
        g.add_node(node["id"], **node)
    for edge in graph_dict.get("edges", []):
        attrs = {
            "relation": edge["relation"],
            "confidence": edge["confidence"],
            "relation_confidence": edge.get("relation_confidence", edge["confidence"]),
        }
        attrs.update(edge.get("features", {}))
        g.add_edge(edge["source"], edge["target"], **attrs)
    return g
