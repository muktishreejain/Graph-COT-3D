"""Occlusion edge emission — nearest-behind rule (matches spatialquestions generator)."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Set, Tuple

import networkx as nx


def _bbox_center(node: dict) -> Tuple[float, float]:
    bb = node.get("bbox", [0, 0, 1, 1])
    return (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0


def _depth(node: dict) -> float:
    c = node.get("centroid", [0, 0, 0])
    return float(c[2])


def _behind_neighbors(G: nx.MultiDiGraph, occluder_id: str) -> Set[str]:
    """Objects behind *occluder_id* (farther from camera than occluder)."""
    out: Set[str] = set()
    for u, v, data in G.edges(data=True):
        rel = data.get("relation")
        # edge (farther, nearer, behind): occluded behind occluder
        if rel == "behind" and v == occluder_id:
            out.add(u)
        elif rel == "front_of" and u == occluder_id:
            out.add(v)
    return out


def nearest_behind_occlusion_pairs(G: nx.MultiDiGraph) -> List[Tuple[str, str]]:
    """
    Return (occluder_id, occluded_id) pairs using predicted behind edges + depth sign.

    Matches CLEVR spatialquestions rule: among objects behind the occluder, the
    nearest in pixel space is partially occluded. Smaller depth = nearer occluder.
    """
    pairs: List[Tuple[str, str]] = []
    for occluder_id in G.nodes:
        node_i = G.nodes[occluder_id]
        zi = _depth(node_i)
        candidates = _behind_neighbors(G, occluder_id)
        valid = [j for j in candidates if zi < _depth(G.nodes[j])]
        if not valid:
            continue
        cxi, cyi = _bbox_center(node_i)
        nearest = min(
            valid,
            key=lambda j: math.hypot(
                cxi - _bbox_center(G.nodes[j])[0],
                cyi - _bbox_center(G.nodes[j])[1],
            ),
        )
        pairs.append((occluder_id, nearest))
    return pairs


def add_nearest_behind_occlusion_edges(G: nx.MultiDiGraph) -> int:
    """Add occluded_by / occludes edges; return count of directed pairs added."""
    added = 0
    for occluder, occluded in nearest_behind_occlusion_pairs(G):
        pair_conf = min(
            float(G.nodes[occluder].get("confidence", {}).get("existence", 0.5)
                  if isinstance(G.nodes[occluder].get("confidence"), dict) else 0.5),
            float(G.nodes[occluded].get("confidence", {}).get("existence", 0.5)
                  if isinstance(G.nodes[occluded].get("confidence"), dict) else 0.5),
        )
        conf = round(float(max(0.05, pair_conf)), 4)
        G.add_edge(
            occluded, occluder, relation="occluded_by", confidence=conf,
            relation_confidence=conf, occlusion_method="nearest_behind",
        )
        G.add_edge(
            occluder, occluded, relation="occludes", confidence=conf,
            relation_confidence=conf, occlusion_method="nearest_behind",
        )
        added += 2
    return added
