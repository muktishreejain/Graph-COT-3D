"""Scene graph loading and indexing utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def load_scene_graph(path: Path | str) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data


def build_node_index(graph: dict) -> Dict[str, dict]:
    return {n["id"]: n for n in graph.get("nodes", [])}


def build_adjacency(graph: dict) -> Dict[str, List[dict]]:
    """Map source_id → list of outgoing edges."""
    adj: Dict[str, List[dict]] = {}
    for edge in graph.get("edges", []):
        adj.setdefault(edge["source"], []).append(edge)
    return adj


def build_reverse_adjacency(graph: dict) -> Dict[str, List[dict]]:
    """Map target_id → list of incoming edges."""
    rev: Dict[str, List[dict]] = {}
    for edge in graph.get("edges", []):
        rev.setdefault(edge["target"], []).append(edge)
    return rev


def node_matches_filters(node: dict, filters: dict) -> bool:
    """Check if a node satisfies attribute filters."""
    for key, value in filters.items():
        if key == "size":
            node_size = str(node.get("size", "")).lower()
            label = str(node.get("label", "")).lower()
            if node_size == str(value).lower():
                continue
            if value in label.split():
                continue
            return False
        elif key in ("color", "shape", "material"):
            if str(node.get(key, "unknown")).lower() != str(value).lower():
                return False
        elif key == "label":
            if str(node.get("label", "")).lower() != str(value).lower():
                return False
    return True


def filter_nodes(graph: dict, filters: dict) -> Set[str]:
    return {
        n["id"] for n in graph.get("nodes", [])
        if node_matches_filters(n, filters)
    }


# Query traversal: "what is behind anchor" → subjects S with S behind anchor.
# Graph stores at most one depth edge per pair; use complementary relation+direction.
_QUERY_RELATION_TRAVERSAL: Dict[str, List[Tuple[str, str]]] = {
    "behind": [("behind", "incoming"), ("front_of", "outgoing")],
    "front_of": [("front_of", "incoming"), ("behind", "outgoing")],
    "in_front_of": [("front_of", "incoming"), ("behind", "outgoing")],
    "left_of": [("left_of", "incoming"), ("right_of", "outgoing")],
    "right_of": [("right_of", "incoming"), ("left_of", "outgoing")],
    "above": [("resting_on", "incoming"), ("supported_by", "outgoing")],
    "on": [("resting_on", "incoming"), ("supported_by", "outgoing")],
    "below": [("supported_by", "incoming"), ("resting_on", "outgoing")],
    "under": [("supported_by", "incoming"), ("resting_on", "outgoing")],
    "near": [],
    "beside": [],
    "next_to": [],
    "occludes": [("occludes", "outgoing"), ("occluded_by", "incoming")],
}


def get_neighbors(
    graph: dict,
    node_ids: Set[str],
    relation: str,
    direction: str = "outgoing",
) -> Set[str]:
    """
    Traverse spatial relations from a set of anchor nodes.

    direction='outgoing': edge source in node_ids, return targets
    direction='incoming': edge target in node_ids, return sources
    """
    result: Set[str] = set()
    for edge in graph.get("edges", []):
        if edge.get("relation") != relation:
            continue
        if direction == "outgoing" and edge["source"] in node_ids:
            result.add(edge["target"])
        elif direction == "incoming" and edge["target"] in node_ids:
            result.add(edge["source"])
    return result


def intersect(a: Set[str], b: Set[str]) -> Set[str]:
    return a & b


def _edge_distance(graph: dict, anchor_id: str, neighbor_id: str) -> float:
    best = float("inf")
    for edge in graph.get("edges", []):
        if edge["source"] == anchor_id and edge["target"] == neighbor_id:
            dist = edge.get("features", {}).get("distance")
            if dist is not None:
                best = min(best, float(dist))
        if edge["source"] == neighbor_id and edge["target"] == anchor_id:
            dist = edge.get("features", {}).get("distance")
            if dist is not None:
                best = min(best, float(dist))
    return best


def query_relation_neighbors(
    graph: dict,
    anchor_ids: Set[str],
    relation: str,
    *,
    prefer_single: bool = False,
) -> Tuple[Set[str], List[List[str]], str]:
    """
    Find objects related to anchor(s) for a natural-language relation query.

    Returns (neighbor_ids, matched_edge_triples, traversal_mode).
    """
    relation = relation.replace("in_front_of", "front_of").replace("on_top_of", "above")
    if relation in ("beside", "next_to"):
        relation = "near"

    result: Set[str] = set()
    edge_triples: List[List[str]] = []
    traversals = _QUERY_RELATION_TRAVERSAL.get(relation, [(relation, "outgoing")])

    if relation == "near" or not traversals:
        idx = build_node_index(graph)
        for aid in anchor_ids:
            if aid not in idx:
                continue
            ac = idx[aid]["centroid"]
            for node in graph.get("nodes", []):
                nid = node["id"]
                if nid in anchor_ids:
                    continue
                bc = node["centroid"]
                dist = sum((float(ac[i]) - float(bc[i])) ** 2 for i in range(3)) ** 0.5
                if dist < 0.35:
                    result.add(nid)
        return result, edge_triples, "near_radius"

    for rel, direction in traversals:
        batch = get_neighbors(graph, anchor_ids, rel, direction=direction)
        result |= batch
        for edge in graph.get("edges", []):
            if edge.get("relation") != rel:
                continue
            if direction == "outgoing" and edge["source"] in anchor_ids and edge["target"] in batch:
                edge_triples.append([edge["source"], edge["target"], rel])
            elif direction == "incoming" and edge["target"] in anchor_ids and edge["source"] in batch:
                edge_triples.append([edge["source"], edge["target"], rel])

    if prefer_single and len(result) > 1 and len(anchor_ids) == 1:
        anchor = next(iter(anchor_ids))
        ranked = sorted(
            result,
            key=lambda nid: _edge_distance(graph, anchor, nid),
        )
        result = {ranked[0]}
        edge_triples = [
            t for t in edge_triples
            if t[0] in result or t[1] in result
        ]

    mode = "+".join(f"{r}:{d}" for r, d in traversals)
    return result, edge_triples, mode


def node_label(node: dict) -> str:
    return str(node.get("label", node.get("id", "?")))


def get_attribute(node: dict, attribute: str) -> str:
    attribute = attribute.lower()
    if attribute in ("color", "shape", "material"):
        return str(node.get(attribute, "unknown"))
    if attribute == "size":
        tokens = str(node.get("label", "")).lower().split()
        for t in ("large", "small"):
            if t in tokens:
                return t
        return "unknown"
    if attribute == "label":
        return node_label(node)
    return "unknown"
