"""
Scene Graph Builder — Stage 5
==============================
Constructs a directed 3D scene graph using NetworkX from per-object 3D data
and CLIP embeddings of masked crops.

Node attributes:
    id            str
    label         str    (cube / sphere / cylinder)
    color         str    (red / green / blue / yellow / purple / cyan / brown / gray)
    shape         str    (cube / sphere / cylinder)
    material      str    (rubber / metal)
    x, y, z       float  (centroid from objects_3d.json)
    width, height, depth  float  (extent)
    visibility    float  (0..1)
    clip_embedding  list[float]  (512-d, optional)
    bbox          list[float]   ([x1,y1,x2,y2])

Edge attributes (one edge per directed relation pair).
A node pair may have MULTIPLE simultaneous relations (e.g. behind + right_of),
so this builder uses MultiDiGraph to avoid relation overwrite.

Each edge stores:
    relation      str    (behind / front_of / left_of / right_of / overlap / occluded_by)
    distance      float  (3D Euclidean)
    depth_difference  float
    overlap_ratio float  (2D bbox IoU)
    occlusion_score   float
    relative_angle    float  (degrees in XY plane)
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import networkx as nx
import numpy as np
from PIL import Image

from graphspar3d.utils.spatial_relations import mask_occlusion_score

logger = logging.getLogger(__name__)


# ── Color classification ──────────────────────────────────────────────────────

CLEVR_COLORS = ["red", "green", "blue", "yellow", "purple", "cyan", "brown", "gray"]

# CLEVR scene background (~RGB 140,140,140) — exclude from color estimation.
_CLEVR_BG_RGB = np.array([140, 140, 140], dtype=np.int16)
_MIN_SATURATION = 45
_MIN_VALUE = 50
_MAX_VALUE = 245

# OpenCV HSV centroids (H 0–179) for hue voting on saturated masked pixels.
_COLOR_HUE_CENTERS: Dict[str, List[int]] = {
    "red": [0, 175],
    "brown": [12],
    "yellow": [28],
    "green": [60],
    "cyan": [88],
    "blue": [112],
    "purple": [142],
}

CLEVR_SHAPES = {"cube", "sphere", "cylinder"}

# Coordinate convention: +x = image-right; smaller z = closer (front).
_DIRECTIONAL_RELATIONS = frozenset({
    "left_of", "right_of", "front_of", "behind", "occluded_by",
})
_INVERSE_RELATION = {
    "left_of": "right_of",
    "right_of": "left_of",
    "front_of": "behind",
    "behind": "front_of",
}
_TRANSITIVE_RELATIONS = ("front_of", "left_of")


@dataclass
class SceneGraphRelationConfig:
    depth_threshold: float = 0.05
    lateral_threshold: float = 0.05
    occlusion_score_min: float = 0.15
    relation_temperature: float = 0.05
    sphere_bbox_aspect_min: float = 0.7
    sphere_bbox_aspect_max: float = 1.4
    unreliable_mask_edge_weight: float = 0.35
    extent_z_lateral_ratio_max: float = 1.5
    size_small_bbox_ratio: float = 0.65
    size_small_lateral_ratio: float = 0.55
    confidence_weighted_edges: bool = True
    support_relations: bool = True
    support_vertical_tol: float = 0.04
    support_overlap_min: float = 0.12
    ground_contact_tol: float = 0.05
    consistency_regularizer: bool = True
    referring_expressions: bool = True
    # Sparsify only near/support edges (never directional). 0 = disabled.
    k_nearest_spatial_neighbors: int = 0
    # Add explicit near edges to K nearest neighbors (by 3D distance) when not already linked.
    adaptive_near_k: int = 2
    sparsify_near_edges: bool = True
    visibility_uncertain_threshold: float = 0.35


def _align_mask(mask: Optional[np.ndarray], shape: Tuple[int, int]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    fg = mask.astype(bool)
    h, w = shape
    if fg.shape != (h, w):
        mask_u8 = fg.astype(np.uint8) * 255
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        fg = mask_u8 > 127
    return fg


def _foreground_mask(crop_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Pixels belonging to the object (never background floor/walls)."""
    h, w = crop_rgb.shape[:2]
    fg = _align_mask(mask, (h, w))
    if fg is None:
        fg = (crop_rgb > 10).any(axis=2)
        bg_dist = np.abs(crop_rgb.astype(np.int16) - _CLEVR_BG_RGB).sum(axis=2)
        fg = fg & (bg_dist > 30)
    return fg


def _chromatic_mask(hsv: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Masked object pixels with enough saturation/value for hue estimation."""
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    return fg & (s >= _MIN_SATURATION) & (v >= _MIN_VALUE) & (v <= _MAX_VALUE)


def _circular_hue_distance(h: np.ndarray, center: int) -> np.ndarray:
    d = np.abs(h.astype(np.int16) - center)
    return np.minimum(d, 180 - d).astype(np.float32)


def _hue_vote_scores(pixels_h: np.ndarray) -> Dict[str, float]:
    if pixels_h.size == 0:
        return {c: 0.0 for c in CLEVR_COLORS if c != "gray"}
    scores: Dict[str, float] = {}
    for color, centers in _COLOR_HUE_CENTERS.items():
        dist = np.stack([_circular_hue_distance(pixels_h, c) for c in centers], axis=1)
        min_dist = dist.min(axis=1)
        scores[color] = float(np.exp(-(min_dist ** 2) / (2.0 * 14.0 ** 2)).sum())
    return scores


def classify_color_with_confidence(
    crop_rgb: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[str, float]:
    """
    Classify CLEVR color from masked pixels using robust median-hue voting.

    Uses only SAM mask pixels, ignores low-saturation shadows/highlights,
    and scores hue clusters for confidence.
    """
    if crop_rgb.size == 0:
        return "unknown", 0.0

    fg = _foreground_mask(crop_rgb, mask)
    if int(fg.sum()) < 10:
        return "unknown", 0.0

    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    chroma = _chromatic_mask(hsv, fg)
    n_fg = int(fg.sum())
    n_chroma = int(chroma.sum())

    h_fg = hsv[:, :, 0][fg].astype(np.float32)
    s_fg = hsv[:, :, 1][fg].astype(np.float32)
    v_fg = hsv[:, :, 2][fg].astype(np.float32)
    med_s = float(np.median(s_fg))
    med_v = float(np.median(v_fg))

    if n_chroma < max(12, int(0.08 * n_fg)):
        if med_s < 40 and 55 <= med_v <= 210:
            purity = float(np.mean(s_fg < 45))
            return "gray", round(float(np.clip(0.45 + 0.5 * purity, 0.45, 0.95)), 4)
        h_vote = h_fg if n_chroma < 5 else hsv[:, :, 0][chroma].astype(np.float32)
    else:
        h_vote = hsv[:, :, 0][chroma].astype(np.float32)

    scores = _hue_vote_scores(h_vote)
    if not scores or max(scores.values()) <= 0:
        return "gray", 0.4

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_color, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if best_color == "brown" and med_v > 175:
        scores_no_brown = {k: v for k, v in scores.items() if k != "brown"}
        if scores_no_brown:
            best_color = max(scores_no_brown, key=scores_no_brown.get)

    # Metallic purple: chromatic pixels may be sparse but hue cluster still wins.
    if best_color == "gray" or (best_color == "brown" and scores.get("purple", 0) > best_score * 0.55):
        if scores.get("purple", 0) >= second_score and scores["purple"] > 0:
            best_color = "purple"
            best_score = scores["purple"]

    if best_color in ("blue", "purple") and scores.get("cyan", 0) > best_score * 0.7:
        if scores["cyan"] >= scores.get("blue" if best_color == "purple" else "purple", 0):
            best_color = "cyan"
            best_score = scores["cyan"]

    # Achromatic fast-path: low saturation objects should not become yellow.
    if best_color == "yellow" and med_s < 55:
        yellow_hue_strength = scores.get("yellow", 0) / max(sum(scores.values()), 1e-6)
        if yellow_hue_strength < 0.45 or med_v < 140:
            best_color = "gray"
            best_score = max(best_score * 0.6, 0.5)

    purity = best_score / max(float(h_vote.size), 1.0)
    dominance = (best_score - second_score) / max(best_score, 1e-6)
    s_chroma = hsv[:, :, 1][chroma].astype(np.float32) if n_chroma else s_fg
    sat_consistency = 1.0 - float(np.clip(np.std(s_chroma) / max(float(np.mean(s_chroma)), 1.0), 0.0, 1.0))
    confidence = float(np.clip(0.35 + 0.4 * purity + 0.35 * dominance + 0.2 * sat_consistency, 0.35, 0.99))
    return best_color, round(confidence, 4)


def classify_color(crop_rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> str:
    """Classify CLEVR object color from a crop (optionally constrained by SAM mask)."""
    color, _ = classify_color_with_confidence(crop_rgb, mask=mask)
    return color


def classify_material(crop_rgb: np.ndarray) -> str:
    """
    Classify CLEVR material (rubber = matte, metal = shiny) from a crop.

    Metal objects exhibit bright specular highlights (high max/mean brightness ratio).
    """
    if crop_rgb.size == 0:
        return "unknown"

    mask = (crop_rgb > 10).any(axis=2)
    if mask.sum() < 10:
        return "unknown"

    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(float)
    vals = gray[mask]
    mean_v = vals.mean()
    max_v = vals.max()
    std_v = vals.std()

    shininess_ratio = max_v / max(mean_v, 1.0)
    if shininess_ratio > 1.6 and std_v > 30:
        return "metal"
    return "rubber"


def classify_shape(label: str) -> str:
    """Map a detection label to a CLEVR shape token."""
    label_lower = label.lower()
    for shape in CLEVR_SHAPES:
        if shape in label_lower:
            return shape
    if "ball" in label_lower:
        return "sphere"
    return "unknown"


# ── Edge geometry helpers ─────────────────────────────────────────────────────

def _bbox_iou(a: List[float], b: List[float]) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    xa1, ya1, xa2, ya2 = a
    xb1, yb1, xb2, yb2 = b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _compute_edge_features(
    a: dict,
    b: dict,
    mask_a: Optional[np.ndarray] = None,
    mask_b: Optional[np.ndarray] = None,
) -> dict:
    """Compute all edge features between two node dicts."""
    ca = np.array(a["centroid"])
    cb = np.array(b["centroid"])
    diff = cb - ca

    distance = float(np.linalg.norm(diff))
    depth_difference = float(diff[2])  # positive = b is further from camera
    overlap_ratio = _bbox_iou(a["bbox"], b["bbox"])

    depth_a = float(ca[2])
    depth_b = float(cb[2])

    if mask_a is not None and mask_b is not None:
        occ_a_by_b = mask_occlusion_score(mask_a, mask_b, depth_a, depth_b)
        occ_b_by_a = mask_occlusion_score(mask_b, mask_a, depth_b, depth_a)
        occlusion_score = max(occ_a_by_b, occ_b_by_a)
    else:
        occlusion_score = 0.0

    relative_angle = float(math.degrees(math.atan2(diff[1], diff[0])))

    return {
        "distance": round(distance, 6),
        "depth_difference": round(depth_difference, 6),
        "depth_gap": round(abs(depth_difference), 6),
        "overlap_ratio": round(overlap_ratio, 4),
        "occlusion_score": round(occlusion_score, 4),
        "relative_angle": round(relative_angle, 2),
    }


def _bbox_aspect_ratio(bbox: List[float]) -> float:
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    w = max(x2 - x1, 1e-3)
    h = max(y2 - y1, 1e-3)
    return min(w, h) / max(w, h)


def _largest_mask_component(mask: np.ndarray) -> np.ndarray:
    mask_u8 = mask.astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return mask.astype(bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best


def _sanitize_sphere_mask(
    obj_id: str,
    mask: Optional[np.ndarray],
    shape: str,
    bbox: List[float],
    cfg: SceneGraphRelationConfig,
) -> Tuple[Optional[np.ndarray], float, bool]:
    """Re-tighten leaky sphere masks; down-weight edges when unreliable."""
    if mask is None or shape != "sphere":
        return mask, 1.0, True
    aspect = _bbox_aspect_ratio(bbox)
    if cfg.sphere_bbox_aspect_min <= aspect <= cfg.sphere_bbox_aspect_max:
        return mask, 1.0, True
    logger.warning(
        "[SceneGraph] %s: sphere mask unreliable (bbox aspect %.2f not in [%.2f, %.2f]) — "
        "re-tightening to largest CC, edge weight=%.2f",
        obj_id, aspect, cfg.sphere_bbox_aspect_min, cfg.sphere_bbox_aspect_max,
        cfg.unreliable_mask_edge_weight,
    )
    tightened = _largest_mask_component(mask)
    return tightened, cfg.unreliable_mask_edge_weight, False


def _sanitize_extent(
    extent: List[float],
    obj_id: str,
    cfg: SceneGraphRelationConfig,
) -> List[float]:
    ex = [abs(float(v)) for v in (extent or [0, 0, 0])[:3]]
    if len(ex) < 3:
        return ex
    lateral = max(ex[0], ex[1], 1e-6)
    z_ratio = ex[2] / lateral
    if z_ratio > cfg.extent_z_lateral_ratio_max:
        clipped_z = lateral * cfg.extent_z_lateral_ratio_max
        logger.info(
            "[SceneGraph] %s: clipping noisy depth extent (z/lateral=%.2f > %.2f)",
            obj_id, z_ratio, cfg.extent_z_lateral_ratio_max,
        )
        ex[2] = clipped_z
    return ex


def _infer_lateral_size(
    extent: List[float],
    bbox: Optional[List[float]],
    mask_area: int,
    scene_bbox_areas: List[float],
    scene_lateral: List[float],
    cfg: SceneGraphRelationConfig,
    *,
    vggt_size: Optional[str] = None,
    vggt_size_confidence: float = 0.0,
    vggt_size_source: str = "",
) -> str:
    """Size from VGGT 3D lateral extent; legacy 2D vote only when VGGT size unavailable."""
    if vggt_size in ("small", "large") and vggt_size_source in ("metric_3d_lateral", "vggt_extent"):
        return vggt_size
    if vggt_size in ("small", "large") and vggt_size_confidence >= 0.35:
        return vggt_size

    import statistics
    lateral = max(float(extent[0]), float(extent[1])) if extent else 0.0
    lat_vals = [v for v in scene_lateral if v > 0]
    if lateral > 0 and lat_vals:
        med = statistics.median(lat_vals)
        return "small" if lateral < cfg.size_small_lateral_ratio * med else "large"
    return "large"


def _infer_lateral_size_legacy(
    extent: List[float],
    bbox: Optional[List[float]],
    mask_area: int,
    scene_bbox_areas: List[float],
    scene_lateral: List[float],
    cfg: SceneGraphRelationConfig,
) -> str:
    """Legacy 2D vote (bbox + lateral + mask area) — diagnostics only."""
    from graphspar3d.utils.object_labeling import bbox_area, infer_size_from_bbox

    bbox_sz = infer_size_from_bbox(
        bbox, scene_bbox_areas, small_ratio=cfg.size_small_bbox_ratio,
    )
    lateral = max(float(extent[0]), float(extent[1])) if extent else 0.0
    lat_vals = [v for v in scene_lateral if v > 0]
    lateral_sz = "large"
    if lateral > 0 and lat_vals:
        import statistics
        med = statistics.median(lat_vals)
        lateral_sz = "small" if lateral < cfg.size_small_lateral_ratio * med else "large"

    if mask_area > 0 and scene_bbox_areas:
        areas = [float(a) for a in scene_bbox_areas if float(a) > 0]
        if areas:
            import statistics
            med_a = statistics.median(areas)
            area_sz = "small" if mask_area < cfg.size_small_bbox_ratio * med_a else "large"
            votes = [bbox_sz, lateral_sz, area_sz]
            return "small" if votes.count("small") >= 2 else "large"
    return bbox_sz if bbox_sz == lateral_sz else (
        "small" if bbox_sz == "small" and lateral_sz == "small" else bbox_sz
    )


def _rebuild_label(size: str, color: str, shape: str) -> str:
    from graphspar3d.utils.object_labeling import canonicalize_object_label, validate_canonical_label

    if not shape or shape == "unknown":
        shape = "cube"
    label = f"{size} {color} {shape}"
    try:
        validate_canonical_label(label)
        return label
    except Exception:
        return canonicalize_object_label(label, color=color, shape=shape)


def _logistic_relation_confidence(
    offset: float,
    threshold: float,
    temperature: float,
) -> float:
    x = (abs(offset) - threshold) / max(temperature, 1e-6)
    return float(1.0 / (1.0 + math.exp(-x)))


def _node_pair_confidence(node_a: dict, node_b: dict) -> float:
    ca = node_a.get("confidence", {})
    cb = node_b.get("confidence", {})
    if not isinstance(ca, dict):
        ca = {}
    if not isinstance(cb, dict):
        cb = {}
    geom = min(float(ca.get("geometry", 0.5)), float(cb.get("geometry", 0.5)))
    exist = min(float(ca.get("existence", 0.5)), float(cb.get("existence", 0.5)))
    return float(np.clip(0.55 * geom + 0.45 * exist, 0.05, 1.0))


def _dense_directional_edges_for_ordered_pair(
    id_src: str,
    id_tgt: str,
    node_src: dict,
    node_tgt: dict,
    cfg: SceneGraphRelationConfig,
) -> List[Tuple[str, str, str, float]]:
    """
    Emit all-pairs directional edges for ordered (src, tgt), src != tgt.

    Convention (+x = image-right; smaller z = closer / front):
      src left_of  tgt iff x_src < x_tgt
      src right_of tgt iff x_src > x_tgt
      src front_of tgt iff z_src < z_tgt
      src behind   tgt iff z_src > z_tgt

    Confidence is attached for diagnostics only; edges are never dropped by score.
    """
    cs = node_src["centroid"]
    ct = node_tgt["centroid"]
    sx, sz = float(cs[0]), float(cs[2])
    tx, tz = float(ct[0]), float(ct[2])
    edge_w = min(
        float(node_src.get("mask_edge_weight", 1.0)),
        float(node_tgt.get("mask_edge_weight", 1.0)),
    )
    pair_conf = round(float(np.clip(_node_pair_confidence(node_src, node_tgt) * edge_w, 0.05, 1.0)), 4)

    edges: List[Tuple[str, str, str, float]] = []
    if sx < tx:
        edges.append((id_src, id_tgt, "left_of", pair_conf))
    elif sx > tx:
        edges.append((id_src, id_tgt, "right_of", pair_conf))

    if sz < tz:
        edges.append((id_src, id_tgt, "front_of", pair_conf))
    elif sz > tz:
        edges.append((id_src, id_tgt, "behind", pair_conf))
    return edges


def _vertical_bounds(centroid: Sequence[float], extent: Sequence[float]) -> Tuple[float, float]:
    cy = float(centroid[1])
    eh = abs(float(extent[1])) if extent else 0.0
    top = cy - eh / 2.0
    bottom = cy + eh / 2.0
    return top, bottom


def _xz_overlap_ratio(bbox_a: List[float], bbox_b: List[float]) -> float:
    ax1, _, ax2, _ = bbox_a
    bx1, _, bx2, _ = bbox_b
    ix1, ix2 = max(ax1, bx1), min(ax2, bx2)
    if ix2 <= ix1:
        return 0.0
    inter = ix2 - ix1
    union = (ax2 - ax1) + (bx2 - bx1) - inter
    return float(inter / union) if union > 0 else 0.0


def _add_support_relations(
    G: nx.MultiDiGraph,
    node_data: Dict[str, dict],
    cfg: SceneGraphRelationConfig,
) -> int:
    if not node_data:
        return 0
    added = 0
    bottoms = [_vertical_bounds(nd["centroid"], nd["extent"])[1] for nd in node_data.values()]
    ground_y = max(bottoms)

    for oid, nd in node_data.items():
        bottom = _vertical_bounds(nd["centroid"], nd["extent"])[1]
        if abs(bottom - ground_y) <= cfg.ground_contact_tol:
            G.nodes[oid]["on_ground"] = True
            added += 1
            logger.info("[SceneGraph] support: %s on_ground (bottom y=%.3f)", oid, bottom)

    for id_a, id_b in combinations(node_data.keys(), 2):
        a, b = node_data[id_a], node_data[id_b]
        top_a, bottom_a = _vertical_bounds(a["centroid"], a["extent"])
        top_b, bottom_b = _vertical_bounds(b["centroid"], b["extent"])
        dist = float(np.linalg.norm(np.array(a["centroid"]) - np.array(b["centroid"])))
        xz = _xz_overlap_ratio(a["bbox"], b["bbox"])
        if xz < cfg.support_overlap_min:
            continue
        if (
            abs(bottom_a - top_b) <= cfg.support_vertical_tol
            and float(a["centroid"][2]) <= float(b["centroid"][2]) + cfg.depth_threshold
        ):
            conf = round(float(np.clip(0.65 + 0.25 * xz, 0.01, 1.0)), 4)
            G.add_edge(id_a, id_b, relation="resting_on", confidence=conf, distance=dist)
            G.add_edge(id_b, id_a, relation="supported_by", confidence=conf, distance=dist)
            added += 2
            logger.info("[SceneGraph] support: %s resting_on %s (xz_overlap=%.2f)", id_a, id_b, xz)
        elif (
            abs(bottom_b - top_a) <= cfg.support_vertical_tol
            and float(b["centroid"][2]) <= float(a["centroid"][2]) + cfg.depth_threshold
        ):
            conf = round(float(np.clip(0.65 + 0.25 * xz, 0.01, 1.0)), 4)
            G.add_edge(id_b, id_a, relation="resting_on", confidence=conf, distance=dist)
            G.add_edge(id_a, id_b, relation="supported_by", confidence=conf, distance=dist)
            added += 2
            logger.info("[SceneGraph] support: %s resting_on %s (xz_overlap=%.2f)", id_b, id_a, xz)
    return added


def _minimal_referring_expression(
    node: dict,
    all_nodes: List[dict],
) -> Tuple[dict, bool]:
    attrs = ("size", "color", "shape")
    for r in range(1, len(attrs) + 1):
        for combo in combinations(attrs, r):
            subset = {k: node.get(k) for k in combo}
            if any(subset.get(k) in (None, "unknown") for k in combo):
                continue
            matches = [
                other for other in all_nodes
                if other["id"] != node["id"]
                and all(other.get(k) == subset[k] for k in combo)
            ]
            if not matches:
                is_unique = len(combo) == 1
                return subset, is_unique
    return {k: node.get(k) for k in attrs}, False


def _assert_antisymmetry(G: nx.MultiDiGraph) -> int:
    """Flag conflicting relations on the same ordered pair (not inverse on reverse pairs)."""
    violations = 0
    by_pair: Dict[Tuple[str, str], set] = {}
    for src, tgt, _key, data in G.edges(keys=True, data=True):
        rel = data.get("relation")
        if rel not in _DIRECTIONAL_RELATIONS:
            continue
        by_pair.setdefault((src, tgt), set()).add(rel)

    conflicts = (
        ({"left_of", "right_of"}, "lateral"),
        ({"front_of", "behind"}, "depth"),
    )
    for (src, tgt), rels in by_pair.items():
        for bad_set, axis in conflicts:
            if bad_set.issubset(rels):
                violations += 1
                logger.error(
                    "[SceneGraph] antisymmetry violation on %s->%s (%s): %s",
                    src, tgt, axis, sorted(rels),
                )
    if violations == 0:
        logger.info("[SceneGraph] antisymmetry check passed (%d ordered directional pairs)", len(by_pair))
    return violations


def _enforce_transitivity(G: nx.MultiDiGraph, relation: str) -> int:
    """Add implied transitive edges and log repairs."""
    direct = set()
    for u, v, d in G.edges(data=True):
        if d.get("relation") == relation:
            direct.add((u, v))
    if not direct:
        return 0
    added = 0
    nodes = list(G.nodes)
    for a in nodes:
        for b in nodes:
            if (a, b) not in direct:
                continue
            for c in nodes:
                if (b, c) not in direct or a == c:
                    continue
                if (a, c) in direct:
                    continue
                G.add_edge(
                    a, c, relation=relation, confidence=0.45,
                    distance=0.0, transitive_repair=True,
                )
                added += 1
                logger.info(
                    "[SceneGraph] transitivity repair: added %s -[%s]-> %s via %s",
                    a, relation, c, b,
                )
    return added


_NEAR_PRUNE_RELATIONS = frozenset({"near"})


def _prune_knn_near_edges(G: nx.MultiDiGraph, k: int) -> int:
    """Keep at most *k* outgoing near edges per node (directional edges are never pruned)."""
    if k <= 0:
        return 0
    removed = 0
    for node in list(G.nodes):
        out_edges = [
            (u, v, key, data)
            for u, v, key, data in G.out_edges(node, keys=True, data=True)
            if data.get("relation") in _NEAR_PRUNE_RELATIONS
            and not data.get("transitive_repair")
        ]
        if len(out_edges) <= k:
            continue
        ranked = sorted(
            out_edges,
            key=lambda e: (
                float(e[3].get("distance", float("inf"))),
                -float(e[3].get("confidence", 0.0)),
            ),
        )
        for u, v, key, _ in ranked[k:]:
            if G.has_edge(u, v, key):
                G.remove_edge(u, v, key)
                removed += 1
    if removed:
        logger.info("[SceneGraph] KNN prune: removed %d spatial edge(s) (k=%d per node)", removed, k)
    return removed


def _add_adaptive_near_edges(G: nx.MultiDiGraph, node_data: Dict[str, dict], k: int) -> int:
    """Add near edges to K nearest neighbors (confidence scales with distance)."""
    if k <= 0 or not node_data:
        return 0
    added = 0
    ids = list(node_data.keys())
    for oid in ids:
        ca = np.array(node_data[oid]["centroid"])
        dists: List[Tuple[float, str]] = []
        for other in ids:
            if other == oid:
                continue
            cb = np.array(node_data[other]["centroid"])
            dists.append((float(np.linalg.norm(cb - ca)), other))
        dists.sort(key=lambda x: x[0])
        for dist, tgt in dists[:k]:
            existing = {
                d.get("relation")
                for _u, _v, _key, d in G.out_edges(oid, keys=True, data=True)
                if _v == tgt
            }
            if existing & {"left_of", "right_of", "front_of", "behind", "near"}:
                continue
            conf = round(float(np.clip(1.0 - dist / 2.0, 0.15, 0.95)), 4)
            G.add_edge(oid, tgt, relation="near", confidence=conf, distance=dist)
            added += 1
    if added:
        logger.info("[SceneGraph] adaptive near: added %d near edge(s) (k=%d)", added, k)
    return added


def _apply_consistency_regularizer(G: nx.MultiDiGraph) -> dict:
    report = {"antisymmetry_violations": 0, "transitive_repairs": 0}
    report["antisymmetry_violations"] = _assert_antisymmetry(G)
    for rel in _TRANSITIVE_RELATIONS:
        report["transitive_repairs"] += _enforce_transitivity(G, rel)
    if report["transitive_repairs"]:
        logger.info(
            "[SceneGraph] consistency regularizer: %d transitive edges added",
            report["transitive_repairs"],
        )
    return report


class SceneGraphBuilder:
    """
    Builds a directed NetworkX MultiDiGraph from per-object 3D data and CLIP features.
    """

    def __init__(
        self,
        depth_threshold: float = 0.05,
        lateral_threshold: float = 0.05,
        overlap_iou_threshold: float = 0.15,
        occlusion_iou_threshold: float = 0.10,
        occlusion_depth_threshold: float = 0.05,
        relation_config: Optional[SceneGraphRelationConfig] = None,
        store_clip_embedding: bool = True,
        graph_layout: str = "spring",
        figure_dpi: int = 300,
        figure_size: Tuple[int, int] = (14, 10),
        **relation_kwargs,
    ):
        cfg_fields = {f.name for f in SceneGraphRelationConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        cfg_kwargs = {k: v for k, v in relation_kwargs.items() if k in cfg_fields}
        if "occlusion_score_min" not in cfg_kwargs:
            cfg_kwargs["occlusion_score_min"] = max(0.15, float(occlusion_depth_threshold))
        self.relation_cfg = relation_config or SceneGraphRelationConfig(
            depth_threshold=depth_threshold,
            lateral_threshold=lateral_threshold,
            **cfg_kwargs,
        )
        self.overlap_iou_threshold = overlap_iou_threshold
        self.store_clip_embedding = store_clip_embedding
        self.graph_layout = graph_layout
        self.figure_dpi = figure_dpi
        self.figure_size = figure_size
        self.consistency_report: dict = {}

    def build(
        self,
        objects_3d: Dict[str, dict],
        clip_embeddings: Optional[Dict[str, np.ndarray]] = None,
        object_crops: Optional[Dict[str, np.ndarray]] = None,
        object_attributes: Optional[Dict[str, dict]] = None,
        object_masks: Optional[Dict[str, np.ndarray]] = None,
        mask_meta_by_id: Optional[Dict[str, dict]] = None,
    ) -> nx.MultiDiGraph:
        """
        Build the scene graph DiGraph.

        Args:
            objects_3d:       Dict of object_id → Object3D.to_dict().
            clip_embeddings:  Optional dict of object_id → 512-d array.
            object_crops:     Optional dict of object_id → RGB crop array (for color/material).
            object_attributes: Optional Stage 3 attributes keyed by object id.

        Returns:
            nx.MultiDiGraph with node and edge attributes set.
        """
        G = nx.MultiDiGraph()
        node_data: Dict[str, dict] = {}

        from graphspar3d.utils.object_labeling import bbox_area, canonicalize_object_label, validate_canonical_label

        scene_bbox_areas = [bbox_area(obj.get("bbox")) for obj in objects_3d.values()]
        sanitized_extents = {
            oid: _sanitize_extent(obj.get("extent", [0, 0, 0]), oid, self.relation_cfg)
            for oid, obj in objects_3d.items()
        }
        scene_lateral = [max(e[0], e[1]) for e in sanitized_extents.values() if e]

        object_attributes = object_attributes or {}
        object_masks = object_masks or {}
        mask_edge_weights: Dict[str, float] = {}
        for obj_id, mask in list(object_masks.items()):
            obj_rec = objects_3d.get(obj_id, {})
            attr_pre = object_attributes.get(obj_id, {})
            shape_pre = attr_pre.get("shape", classify_shape(obj_rec.get("label", "")))
            bbox_pre = obj_rec.get("bbox", [0, 0, 1, 1])
            tightened, weight, _ = _sanitize_sphere_mask(
                obj_id, mask, shape_pre, bbox_pre, self.relation_cfg,
            )
            object_masks[obj_id] = tightened
            mask_edge_weights[obj_id] = weight

        # ── Add nodes ─────────────────────────────────────────────────────────
        for obj_id, obj in objects_3d.items():
            raw_label = obj.get("label", "object")
            centroid = obj["centroid"]
            extent = sanitized_extents[obj_id]
            attr = object_attributes.get(obj_id, {})
            mask_meta = (mask_meta_by_id or {}).get(obj_id, {})

            if attr:
                color = attr.get("color", "unknown")
                material = "unknown"
                shape = attr.get("shape", classify_shape(attr.get("object_name", raw_label)))
                size = _infer_lateral_size(
                    extent,
                    obj.get("bbox"),
                    int(mask_meta.get("area", mask_meta.get("mask_area", 0))),
                    scene_bbox_areas,
                    scene_lateral,
                    self.relation_cfg,
                    vggt_size=str(attr.get("size_prediction") or attr.get("size") or "").lower(),
                    vggt_size_confidence=float(attr.get("size_confidence", 0.0)),
                    vggt_size_source=str(attr.get("size_source", "")),
                )
                label = _rebuild_label(size, color, shape)
                if label != attr.get("object_name", raw_label):
                    logger.info(
                        "[SceneGraph] %s: size corrected %r → %r",
                        obj_id, attr.get("object_name"), label,
                    )
                try:
                    validate_canonical_label(label)
                except Exception:
                    label = canonicalize_object_label(
                        label,
                        color=color,
                        shape=shape,
                        extent=extent,
                        bbox=obj.get("bbox"),
                        scene_bbox_areas=scene_bbox_areas,
                    )
            else:
                # Color from crop if available
                if object_crops and obj_id in object_crops:
                    crop = object_crops[obj_id]
                    color = classify_color(crop)
                else:
                    color = "unknown"
                material = "unknown"

                shape = classify_shape(raw_label)
                label = canonicalize_object_label(
                    raw_label,
                    color=color,
                    shape=shape,
                    extent=extent,
                    bbox=obj.get("bbox"),
                    scene_bbox_areas=scene_bbox_areas,
                )
                validate_canonical_label(label)
                if label != raw_label:
                    logger.info("  Label normalized: %r → %r", raw_label, label)

            clip_emb = None
            if clip_embeddings and obj_id in clip_embeddings:
                clip_emb = clip_embeddings[obj_id] if self.store_clip_embedding else None

            attr_conf = attr.get("confidence", {})
            if isinstance(attr_conf, (int, float)):
                attr_conf = {"overall": float(attr_conf)}

            from graphspar3d.utils.geometry_filter import existence_confidence
            existence = existence_confidence(
                int(obj.get("num_points", 0)),
                int(mask_meta.get("area", 0)),
                float(mask_meta.get("sam_score", 0.9)),
            )

            node_attrs = {
                "id": obj_id,
                "label": label,
                "color": color,
                "shape": shape,
                "material": material,
                "centroid": centroid,
                "x": centroid[0],
                "y": centroid[1],
                "z": centroid[2],
                "width": extent[0],
                "height": extent[1],
                "depth": extent[2],
                "extent": extent,
                "visibility": obj.get("visibility_estimate", 1.0),
                "bbox": obj.get("bbox", [0, 0, 1, 1]),
                "clip_embedding": clip_emb.tolist() if hasattr(clip_emb, "tolist") else clip_emb,
                "fallback_used": obj.get("fallback_used", False),
                "scale_is_metric": False,
                "size": label.split()[0] if label else "large",
                "mask_edge_weight": mask_edge_weights.get(obj_id, 1.0),
                "mask_reliable": mask_edge_weights.get(obj_id, 1.0) >= 0.99,
                "is_unique_referent": False,
                "shape_source": attr.get("shape_source", "unknown"),
                "shape_reliable": attr.get("shape_reliable", True),
                "on_ground": False,
                "confidence": {
                    "existence": existence,
                    "color": attr_conf.get("color", attr.get("color_confidence", 0.5)),
                    "shape": attr_conf.get("shape", attr.get("shape_confidence", 0.5)),
                    "material": attr_conf.get("material", attr.get("material_confidence", 0.5)),
                    "size": attr_conf.get("size", attr.get("size_confidence", 0.5)),
                    "geometry": float(obj.get("geometry_reliability", 0.5)),
                },
            }
            G.add_node(obj_id, **node_attrs)
            node_data[obj_id] = node_attrs

        if self.relation_cfg.referring_expressions:
            all_nodes = list(node_data.values())
            for oid, nd in node_data.items():
                min_expr, is_unique = _minimal_referring_expression(nd, all_nodes)
                nd["min_referring_expression"] = min_expr
                nd["is_unique_referent"] = is_unique
                G.nodes[oid]["min_referring_expression"] = min_expr
                G.nodes[oid]["is_unique_referent"] = is_unique

        # ── Add edges ─────────────────────────────────────────────────────────
        obj_ids = list(node_data.keys())

        for id_src in obj_ids:
            for id_tgt in obj_ids:
                if id_src == id_tgt:
                    continue
                src = node_data[id_src]
                tgt = node_data[id_tgt]
                m_src = object_masks.get(id_src)
                m_tgt = object_masks.get(id_tgt)
                feats = _compute_edge_features(src, tgt, m_src, m_tgt)
                pair_edges = _dense_directional_edges_for_ordered_pair(
                    id_src, id_tgt, src, tgt, self.relation_cfg,
                )
                for src_id, tgt_id, rel, conf in pair_edges:
                    G.add_edge(
                        src_id, tgt_id, relation=rel, confidence=conf,
                        overlap_ratio=feats["overlap_ratio"],
                        **{k: v for k, v in feats.items() if k != "overlap_ratio"},
                    )

        if self.relation_cfg.support_relations:
            _add_support_relations(G, node_data, self.relation_cfg)

        prune_k = int(self.relation_cfg.k_nearest_spatial_neighbors)
        pruned = (
            _prune_knn_near_edges(G, prune_k)
            if prune_k > 0 and self.relation_cfg.sparsify_near_edges
            else 0
        )
        near_added = _add_adaptive_near_edges(
            G, node_data, int(self.relation_cfg.adaptive_near_k),
        )

        if self.relation_cfg.consistency_regularizer:
            self.consistency_report = _apply_consistency_regularizer(G)
        else:
            self.consistency_report = {}
        self.consistency_report["edges_pruned_knn"] = pruned
        self.consistency_report["near_edges_added"] = near_added

        logger.info(
            "[SceneGraph] Built graph: %d nodes, %d edges (pruned=%d, near_added=%d)",
            G.number_of_nodes(), G.number_of_edges(), pruned, near_added,
        )
        return G

    def to_dict(self, G: nx.MultiDiGraph, image_path: str = "", graph_image: str = "") -> dict:
        """Serialise the graph to a JSON-compatible dict matching the schema."""
        nodes = []
        for node_id, attrs in G.nodes(data=True):
            node_dict = {
                "id": attrs.get("id", node_id),
                "label": attrs.get("label", "unknown"),
                "color": attrs.get("color", "unknown"),
                "shape": attrs.get("shape", "unknown"),
                "material": attrs.get("material", "unknown"),
                "centroid": attrs.get("centroid", [0.0, 0.0, 0.0]),
                "extent": attrs.get("extent", [0.0, 0.0, 0.0]),
                "visibility": attrs.get("visibility", 1.0),
                "visibility_score": attrs.get("visibility_score", attrs.get("visibility", 1.0)),
                "fully_visible": attrs.get("fully_visible", True),
                "partially_visible": attrs.get("partially_visible", False),
                "heavily_occluded": attrs.get("heavily_occluded", False),
                "uncertain": float(attrs.get("visibility", 1.0)) < self.relation_cfg.visibility_uncertain_threshold,
                "bbox": attrs.get("bbox", [0, 0, 1, 1]),
                "scale_is_metric": attrs.get("scale_is_metric", False),
                "size": attrs.get("size", "large"),
                "is_unique_referent": attrs.get("is_unique_referent", False),
                "min_referring_expression": attrs.get("min_referring_expression", {}),
                "on_ground": attrs.get("on_ground", False),
                "mask_reliable": attrs.get("mask_reliable", True),
                "shape_source": attrs.get("shape_source", "unknown"),
                "shape_reliable": attrs.get("shape_reliable", True),
                "confidence": attrs.get("confidence", {}),
            }
            if attrs.get("clip_embedding") is not None:
                node_dict["clip_embedding"] = attrs.get("clip_embedding")
            nodes.append(node_dict)

        edges = []
        for src, tgt, attrs in G.edges(data=True):
            edges.append({
                "source": src,
                "target": tgt,
                "relation": attrs.get("relation", "near"),
                "confidence": attrs.get("confidence", 0.5),
                "relation_confidence": attrs.get("relation_confidence", attrs.get("confidence", 0.5)),
                "features": {
                    "distance": attrs.get("distance", 0.0),
                    "depth_difference": attrs.get("depth_difference", 0.0),
                    "depth_gap": attrs.get("depth_gap", abs(float(attrs.get("depth_difference", 0.0)))),
                    "overlap_ratio": attrs.get("overlap_ratio", 0.0),
                    "occlusion_score": attrs.get("occlusion_score", 0.0),
                    "relative_angle": attrs.get("relative_angle", 0.0),
                },
            })

        payload = {
            "image_path": image_path,
            "nodes": nodes,
            "edges": edges,
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "graph_image": graph_image,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if self.consistency_report:
            payload["consistency_report"] = self.consistency_report
        return payload

    def save_json(self, graph_dict: dict, output_dir: Path) -> Path:
        """Save scene_graph.json."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "scene_graph.json"
        with open(out_path, "w") as f:
            json.dump(graph_dict, f, indent=2)
        logger.info("  Saved → %s (%d nodes, %d edges)", out_path,
                    graph_dict["num_nodes"], graph_dict["num_edges"])
        return out_path

    def save_png(
        self,
        G: nx.MultiDiGraph,
        output_dir: Path,
        out_path: Path | None = None,
    ) -> Path:
        """Render and save scene_graph.png (publication quality)."""
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if G.number_of_nodes() == 0:
            logger.warning("[SceneGraph] Empty graph — skipping visualization.")
            target = out_path or output_dir / "scene_graph.png"
            return target

        # Layout
        if self.graph_layout == "kamada_kawai":
            pos = nx.kamada_kawai_layout(G)
        elif self.graph_layout == "planar" and nx.is_planar(G.to_undirected()):
            pos = nx.planar_layout(G)
        else:
            pos = nx.spring_layout(G, seed=42, k=2.5)

        fig, ax = plt.subplots(figsize=self.figure_size)

        # Node colors from CLEVR color attribute
        _CLEVR_MPLOT_COLORS = {
            "red": "#FF4444", "green": "#44AA44", "blue": "#4466FF",
            "yellow": "#FFEE22", "purple": "#BB44FF", "cyan": "#22EEFF",
            "brown": "#AA6622", "gray": "#AAAAAA", "unknown": "#DDDDDD",
        }

        node_colors = [
            _CLEVR_MPLOT_COLORS.get(G.nodes[n].get("color", "unknown"), "#DDDDDD")
            for n in G.nodes
        ]
        node_labels = {
            n: f"{attrs.get('id', '')}\n{attrs.get('label', '?')}"
            for n, attrs in G.nodes(data=True)
        }

        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_color=node_colors,
            node_size=1800,
            edgecolors="black",
            linewidths=1.5,
        )
        nx.draw_networkx_labels(G, pos, labels=node_labels, ax=ax, font_size=8)

        # Draw edges grouped by relation with distinct colors
        relation_colors = {
            "behind":     "#FF6600",
            "front_of":   "#0066FF",
            "left_of":    "#00AA00",
            "right_of":   "#AA0000",
            "occluded_by": "#990099",
            "resting_on": "#663300",
            "supported_by": "#336633",
            "near":       "#888888",
        }
        relations_present = set(nx.get_edge_attributes(G, "relation").values())

        for relation in relations_present:
            edge_subset = [
                (u, v) for u, v, d in G.edges(data=True) if d.get("relation") == relation
            ]
            if not edge_subset:
                continue
            nx.draw_networkx_edges(
                G, pos, edgelist=edge_subset, ax=ax,
                edge_color=relation_colors.get(relation, "#888888"),
                arrows=True,
                arrowsize=20,
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.15",
                width=2.0,
                min_source_margin=25,
                min_target_margin=25,
            )

        # Legend
        legend_elements = [
            mpatches.Patch(color=relation_colors.get(r, "#888888"), label=r)
            for r in sorted(relations_present)
        ]
        if legend_elements:
            ax.legend(handles=legend_elements, loc="upper left", fontsize=9, framealpha=0.8)

        ax.set_title(
            f"3D Scene Graph  |  {G.number_of_nodes()} nodes, {G.number_of_edges()} edges",
            fontsize=14, fontweight="bold"
        )
        ax.axis("off")
        plt.tight_layout()

        out_path = Path(out_path) if out_path else output_dir / "scene_graph.png"
        fig.savefig(out_path, dpi=self.figure_dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Graph visualization → %s", out_path)
        return out_path
