"""Scene-graph object deduplication before graph construction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GraphAwareDedupConfig:
    """Inference-time duplicate detection (no GT)."""

    iou_threshold: float = 0.45
    containment_threshold: float = 0.85
    centroid_distance: float = 0.10
    depth_distance: float = 0.06
    require_same_color: bool = True
    require_same_shape: bool = True


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / max(union, 1)


def _containment_ratio(inner: np.ndarray, outer: np.ndarray) -> float:
    inter = int((inner & outer).sum())
    return inter / max(int(inner.sum()), 1)


def _centroid_dist(c0: Sequence[float], c1: Sequence[float]) -> float:
    return float(np.linalg.norm(np.array(c0[:3], dtype=np.float64) - np.array(c1[:3], dtype=np.float64)))


def _depth_z(obj: dict) -> float:
    c = obj.get("centroid", [0.0, 0.0, 0.0])
    return float(c[2]) if len(c) > 2 else 0.0


def _attr_color(attr: dict) -> str:
    return str(attr.get("color_prediction") or attr.get("color", "")).lower()


def _attr_shape(attr: dict) -> str:
    return str(attr.get("classifier_shape") or attr.get("shape", "")).lower()


def _existence_confidence(attr: dict, mask_meta: dict, obj_3d: dict) -> float:
    conf = attr.get("confidence", {})
    if isinstance(conf, dict):
        overall = float(conf.get("overall", conf.get("shape", 0.5)))
    else:
        overall = float(conf) if conf else 0.5
    sam = float(mask_meta.get("sam_score", 0.5))
    geom = float(obj_3d.get("geometry_reliability", 0.5))
    return 0.35 * sam + 0.35 * overall + 0.30 * geom


def _depth_quality(obj_3d: dict) -> float:
    depth_std = float(obj_3d.get("depth_std", 0.05))
    return 1.0 / max(depth_std, 1e-4)


def _keep_score(
    obj_id: str,
    *,
    masks_by_id: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    attr_by_id: Dict[str, dict],
    objects_3d: Dict[str, dict],
) -> float:
    mask = object_masks.get(obj_id)
    area = int(masks_by_id.get(obj_id, {}).get("mask_area", mask.sum() if mask is not None else 0))
    conf = _existence_confidence(attr_by_id.get(obj_id, {}), masks_by_id.get(obj_id, {}), objects_3d.get(obj_id, {}))
    depth_q = _depth_quality(objects_3d.get(obj_id, {}))
    return area * conf * depth_q


class _UnionFind:
    def __init__(self, ids: List[str]) -> None:
        self.parent = {i: i for i in ids}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _pair_is_duplicate(
    id_a: str,
    id_b: str,
    *,
    objects_3d: Dict[str, dict],
    attr_by_id: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    cfg: GraphAwareDedupConfig,
) -> Tuple[bool, dict]:
    obj_a = objects_3d[id_a]
    obj_b = objects_3d[id_b]
    mask_a = object_masks.get(id_a)
    mask_b = object_masks.get(id_b)
    if mask_a is None or mask_b is None:
        return False, {}

    attr_a = attr_by_id.get(id_a, {})
    attr_b = attr_by_id.get(id_b, {})
    if cfg.require_same_color and _attr_color(attr_a) != _attr_color(attr_b):
        return False, {}
    if cfg.require_same_shape and _attr_shape(attr_a) != _attr_shape(attr_b):
        return False, {}

    c_dist = _centroid_dist(obj_a.get("centroid", [0, 0, 0]), obj_b.get("centroid", [0, 0, 0]))
    if c_dist > cfg.centroid_distance:
        return False, {}

    z_dist = abs(_depth_z(obj_a) - _depth_z(obj_b))
    if z_dist > cfg.depth_distance:
        return False, {}

    iou = _mask_iou(mask_a, mask_b)
    contain_ab = _containment_ratio(mask_a, mask_b)
    contain_ba = _containment_ratio(mask_b, mask_a)
    overlap_ok = iou >= cfg.iou_threshold
    contain_ok = max(contain_ab, contain_ba) >= cfg.containment_threshold
    if not overlap_ok and not contain_ok:
        return False, {}

    return True, {
        "mask_iou": round(iou, 4),
        "containment_a_in_b": round(contain_ab, 4),
        "containment_b_in_a": round(contain_ba, 4),
        "centroid_distance": round(c_dist, 4),
        "depth_distance": round(z_dist, 4),
        "color": _attr_color(attr_a),
        "shape": _attr_shape(attr_a),
    }


def graph_aware_deduplicate_objects(
    objects_3d: Dict[str, dict],
    attributes: List[dict],
    masks_by_id: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    *,
    cfg: Optional[GraphAwareDedupConfig] = None,
) -> Tuple[Dict[str, dict], List[dict], dict]:
    """
    Merge duplicate detections using mask overlap, containment, 3D proximity,
    depth similarity, and matching predicted color/shape (inference-time only).

    Within each duplicate cluster keeps the node with the best composite score
    (mask area × confidence × depth quality).
    """
    cfg = cfg or GraphAwareDedupConfig()
    attr_by_id = {a["id"]: a for a in attributes}
    ids = list(objects_3d.keys())
    if len(ids) < 2:
        return objects_3d, attributes, {
            "strategy": "graph_aware",
            "nodes_before_dedup": len(ids),
            "nodes_after_dedup": len(ids),
            "duplicates_removed": 0,
            "removed_duplicates": [],
            "merged_objects": [],
            "original_count": len(ids),
            "final_count": len(ids),
            "gate_diagnostics": {
                "pairs_evaluated": 0,
                "pass_color_shape": 0,
                "pass_centroid": 0,
                "pass_depth": 0,
                "pass_overlap": 0,
                "full_duplicate": 0,
            },
        }

    uf = _UnionFind(ids)
    pair_meta: Dict[Tuple[str, str], dict] = {}
    gate_stats = {
        "pairs_evaluated": 0,
        "pass_color_shape": 0,
        "pass_centroid": 0,
        "pass_depth": 0,
        "pass_overlap": 0,
        "full_duplicate": 0,
    }

    for i, id_a in enumerate(ids):
        for id_b in ids[i + 1:]:
            gate_stats["pairs_evaluated"] += 1
            attr_a = attr_by_id.get(id_a, {})
            attr_b = attr_by_id.get(id_b, {})
            if cfg.require_same_color and _attr_color(attr_a) != _attr_color(attr_b):
                continue
            if cfg.require_same_shape and _attr_shape(attr_a) != _attr_shape(attr_b):
                continue
            gate_stats["pass_color_shape"] += 1

            obj_a = objects_3d[id_a]
            obj_b = objects_3d[id_b]
            c_dist = _centroid_dist(obj_a.get("centroid", [0, 0, 0]), obj_b.get("centroid", [0, 0, 0]))
            if c_dist > cfg.centroid_distance:
                continue
            gate_stats["pass_centroid"] += 1

            z_dist = abs(_depth_z(obj_a) - _depth_z(obj_b))
            if z_dist > cfg.depth_distance:
                continue
            gate_stats["pass_depth"] += 1

            mask_a = object_masks.get(id_a)
            mask_b = object_masks.get(id_b)
            if mask_a is None or mask_b is None:
                continue
            iou = _mask_iou(mask_a, mask_b)
            contain_ab = _containment_ratio(mask_a, mask_b)
            contain_ba = _containment_ratio(mask_b, mask_a)
            overlap_ok = iou >= cfg.iou_threshold
            contain_ok = max(contain_ab, contain_ba) >= cfg.containment_threshold
            if not overlap_ok and not contain_ok:
                continue
            gate_stats["pass_overlap"] += 1
            gate_stats["full_duplicate"] += 1

            is_dup, meta = True, {
                "mask_iou": round(iou, 4),
                "containment_a_in_b": round(contain_ab, 4),
                "containment_b_in_a": round(contain_ba, 4),
                "centroid_distance": round(c_dist, 4),
                "depth_distance": round(z_dist, 4),
                "color": _attr_color(attr_a),
                "shape": _attr_shape(attr_a),
            }
            if is_dup:
                uf.union(id_a, id_b)
                pair_meta[(id_a, id_b)] = meta

    clusters: Dict[str, List[str]] = {}
    for oid in ids:
        root = uf.find(oid)
        clusters.setdefault(root, []).append(oid)

    remove: Set[str] = set()
    merged_pairs: List[dict] = []

    for _root, members in clusters.items():
        if len(members) < 2:
            continue
        ranked = sorted(
            members,
            key=lambda oid: _keep_score(
                oid,
                masks_by_id=masks_by_id,
                object_masks=object_masks,
                attr_by_id=attr_by_id,
                objects_3d=objects_3d,
            ),
            reverse=True,
        )
        keep = ranked[0]
        for drop in ranked[1:]:
            remove.add(drop)
            meta = pair_meta.get((keep, drop)) or pair_meta.get((drop, keep)) or {}
            merged_pairs.append({
                "kept": keep,
                "removed": drop,
                "keep_score": round(_keep_score(
                    keep, masks_by_id=masks_by_id, object_masks=object_masks,
                    attr_by_id=attr_by_id, objects_3d=objects_3d,
                ), 2),
                **meta,
            })
            logger.info(
                "[graph_dedup] merged %s into %s (IoU=%.3f color=%s shape=%s)",
                drop, keep, meta.get("mask_iou", 0), meta.get("color", "?"), meta.get("shape", "?"),
            )

    filtered_objects = {k: v for k, v in objects_3d.items() if k not in remove}
    filtered_attrs = [a for a in attributes if a["id"] not in remove]
    n_before = len(objects_3d)
    n_after = len(filtered_objects)
    report = {
        "strategy": "graph_aware",
        "nodes_before_dedup": n_before,
        "nodes_after_dedup": n_after,
        "duplicates_removed": n_before - n_after,
        "removed_duplicates": sorted(remove),
        "merged_objects": merged_pairs,
        "original_count": n_before,
        "final_count": n_after,
        "config": {
            "iou_threshold": cfg.iou_threshold,
            "containment_threshold": cfg.containment_threshold,
            "centroid_distance": cfg.centroid_distance,
            "depth_distance": cfg.depth_distance,
        },
        "gate_diagnostics": gate_stats,
    }
    return filtered_objects, filtered_attrs, report


def _attribute_match_score(a: dict, b: dict, weight: float) -> float:
    score = 0.0
    for key in ("shape", "color"):
        if a.get(key) and a.get(key) == b.get(key):
            score += 1.0
    return weight * score / 2.0


def iou_legacy_deduplicate_objects(
    objects_3d: Dict[str, dict],
    attributes: List[dict],
    masks_by_id: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    *,
    iou_threshold: float = 0.75,
    centroid_distance: float = 0.08,
    attribute_match_weight: float = 0.25,
) -> Tuple[Dict[str, dict], List[dict], dict]:
    """Original IoU + centroid dedup (kept for A/B comparison)."""
    attr_by_id = {a["id"]: a for a in attributes}
    ids = list(objects_3d.keys())
    remove: set = set()
    merged_pairs: List[dict] = []

    for i, id_a in enumerate(ids):
        if id_a in remove:
            continue
        obj_a = objects_3d[id_a]
        attr_a = attr_by_id.get(id_a, {})
        mask_a = object_masks.get(id_a)
        if mask_a is None:
            continue
        for id_b in ids[i + 1:]:
            if id_b in remove:
                continue
            mask_b = object_masks.get(id_b)
            if mask_b is None:
                continue
            iou = _mask_iou(mask_a, mask_b)
            if iou < iou_threshold:
                continue
            dist = _centroid_dist(obj_a.get("centroid", [0, 0, 0]), objects_3d[id_b].get("centroid", [0, 0, 0]))
            if dist > centroid_distance:
                continue
            attr_b = attr_by_id.get(id_b, {})
            attr_bonus = _attribute_match_score(attr_a, attr_b, attribute_match_weight)
            merge_score = iou + attr_bonus - dist
            if merge_score < iou_threshold:
                continue
            area_a = int(masks_by_id.get(id_a, {}).get("mask_area", mask_a.sum()))
            area_b = int(masks_by_id.get(id_b, {}).get("mask_area", mask_b.sum()))
            keep, drop = (id_a, id_b) if area_a >= area_b else (id_b, id_a)
            remove.add(drop)
            merged_pairs.append({
                "kept": keep,
                "removed": drop,
                "mask_iou": round(iou, 4),
                "centroid_distance": round(dist, 4),
                "merge_score": round(merge_score, 4),
            })
            logger.info("[dedup] merged %s into %s (IoU=%.3f)", drop, keep, iou)

    filtered_objects = {k: v for k, v in objects_3d.items() if k not in remove}
    filtered_attrs = [a for a in attributes if a["id"] not in remove]
    n_before = len(objects_3d)
    n_after = len(filtered_objects)
    report = {
        "strategy": "iou_legacy",
        "nodes_before_dedup": n_before,
        "nodes_after_dedup": n_after,
        "duplicates_removed": n_before - n_after,
        "removed_duplicates": sorted(remove),
        "merged_objects": merged_pairs,
        "original_count": n_before,
        "final_count": n_after,
    }
    return filtered_objects, filtered_attrs, report


def deduplicate_objects(
    objects_3d: Dict[str, dict],
    attributes: List[dict],
    masks_by_id: Dict[str, dict],
    object_masks: Dict[str, np.ndarray],
    *,
    strategy: str = "graph_aware",
    iou_threshold: float = 0.75,
    centroid_distance: float = 0.08,
    attribute_match_weight: float = 0.25,
    containment_threshold: float = 0.85,
    depth_distance: float = 0.06,
    graph_iou_threshold: float = 0.45,
) -> Tuple[Dict[str, dict], List[dict], dict]:
    """Dispatch to graph-aware or legacy dedup."""
    if strategy == "graph_aware":
        return graph_aware_deduplicate_objects(
            objects_3d,
            attributes,
            masks_by_id,
            object_masks,
            cfg=GraphAwareDedupConfig(
                iou_threshold=graph_iou_threshold,
                containment_threshold=containment_threshold,
                centroid_distance=centroid_distance,
                depth_distance=depth_distance,
            ),
        )
    return iou_legacy_deduplicate_objects(
        objects_3d,
        attributes,
        masks_by_id,
        object_masks,
        iou_threshold=iou_threshold,
        centroid_distance=centroid_distance,
        attribute_match_weight=attribute_match_weight,
    )
