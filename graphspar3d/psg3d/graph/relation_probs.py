"""Probabilistic relation distributions over 3D edge features."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Dict, List, Optional

import numpy as np

RELATION_LABELS = (
    "behind",
    "front_of",
    "left_of",
    "right_of",
    "near",
    "occluded_by",
    "none",
)

_DEPTH_THRESHOLD = 0.05
_LATERAL_THRESHOLD = 0.05


def _sigmoid(x: float, temperature: float = 0.05) -> float:
    z = x / max(temperature, 1e-6)
    return float(1.0 / (1.0 + math.exp(-z)))


def _softmax(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    keys = list(scores.keys())
    vals = np.array([scores[k] for k in keys], dtype=np.float64)
    vals -= vals.max()
    exp = np.exp(vals)
    probs = exp / exp.sum()
    return {k: round(float(p), 4) for k, p in zip(keys, probs)}


def relation_scores_from_geometry(
    source: dict,
    target: dict,
    features: Optional[dict] = None,
) -> Dict[str, float]:
    """
    Score each relation label for directed edge source → target from centroids.
    """
    sc = np.array(source["centroid"], dtype=np.float64)
    tc = np.array(target["centroid"], dtype=np.float64)
    ax, az = float(sc[0]), float(sc[2])
    bx, bz = float(tc[0]), float(tc[2])
    dist = float(np.linalg.norm(tc - sc))

    scores: Dict[str, float] = {}
    if ax + _LATERAL_THRESHOLD < bx:
        scores["left_of"] = _sigmoid(bx - ax, _LATERAL_THRESHOLD)
    elif ax > bx + _LATERAL_THRESHOLD:
        scores["right_of"] = _sigmoid(ax - bx, _LATERAL_THRESHOLD)

    if az + _DEPTH_THRESHOLD < bz:
        scores["front_of"] = _sigmoid(bz - az, _DEPTH_THRESHOLD)
    elif az > bz + _DEPTH_THRESHOLD:
        scores["behind"] = _sigmoid(az - bz, _DEPTH_THRESHOLD)

    near_score = math.exp(-dist / 0.35)
    if near_score > 0.15:
        scores["near"] = near_score

    if features:
        occ = float(features.get("occlusion_score", 0.0))
        if occ > 0.12 and bz < az:
            scores["occluded_by"] = min(1.0, occ * 2.0)

    if not scores:
        scores["none"] = 1.0
    else:
        scores["none"] = max(0.02, 1.0 - max(scores.values()))
    return scores


def relation_probs_from_scores(scores: Dict[str, float]) -> Dict[str, float]:
    return _softmax(scores)


def enrich_scene_graph_with_relation_probs(scene_graph: dict) -> dict:
    """Attach relation_probs to every edge; store calibration metadata on graph."""
    graph = deepcopy(scene_graph)
    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    enriched_edges: List[dict] = []

    for edge in graph.get("edges", []):
        e = deepcopy(edge)
        src = nodes.get(edge["source"])
        tgt = nodes.get(edge["target"])
        feats = edge.get("features", {})
        if src and tgt:
            scores = relation_scores_from_geometry(src, tgt, feats)
            probs = relation_probs_from_scores(scores)
            rel = edge.get("relation", "near")
            e["relation_probs"] = probs
            e["relation_confidence"] = float(probs.get(rel, edge.get("confidence", 0.5)))
            e["depth_gap"] = feats.get("depth_gap", abs(float(feats.get("depth_difference", 0.0))))
        else:
            e["relation_probs"] = {rel: 1.0 for rel in RELATION_LABELS}
        enriched_edges.append(e)

    graph["edges"] = enriched_edges
    graph["probabilistic_graph"] = True
    graph["relation_prob_model"] = "geometry_softmax_v1"
    return graph
