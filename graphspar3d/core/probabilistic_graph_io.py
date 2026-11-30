"""Probabilistic relation traversal over relation_probs annotations."""

from __future__ import annotations

from typing import List, Set, Tuple

from graphspar3d.core.scene_graph_io import build_node_index, get_neighbors

_DEFAULT_THRESHOLD = 0.25


def _edge_prob(graph: dict, src: str, tgt: str, relation: str) -> float:
    best = 0.0
    for e in graph.get("edges", []):
        if e["source"] == src and e["target"] == tgt:
            probs = e.get("relation_probs", {})
            if probs:
                best = max(best, float(probs.get(relation, 0.0)))
            if e.get("relation") == relation:
                best = max(best, float(e.get("confidence", 0.5)))
    return best


def query_relation_neighbors_probabilistic(
    graph: dict,
    anchor_ids: Set[str],
    relation: str,
    *,
    prefer_single: bool = False,
    prob_threshold: float = _DEFAULT_THRESHOLD,
) -> Tuple[Set[str], List[List[str]], str]:
    """
    Traverse relations using relation_probs when present; fall back to hard edges.
    """
    from graphspar3d.core.scene_graph_io import query_relation_neighbors

    relation = relation.replace("in_front_of", "front_of")
    if not graph.get("probabilistic_graph"):
        return query_relation_neighbors(graph, anchor_ids, relation, prefer_single=prefer_single)

    hard_neighbors, edge_triples, mode = query_relation_neighbors(
        graph, anchor_ids, relation, prefer_single=False,
    )
    idx = build_node_index(graph)
    prob_neighbors: Set[str] = set()

    for aid in anchor_ids:
        if aid not in idx:
            continue
        for nid, nd in idx.items():
            if nid in anchor_ids:
                continue
            p_fwd = _edge_prob(graph, aid, nid, relation)
            p_rev = _edge_prob(graph, nid, aid, _inverse_relation(relation))
            p = max(p_fwd, p_rev)
            if p >= prob_threshold:
                prob_neighbors.add(nid)

    result = hard_neighbors | prob_neighbors
    result -= anchor_ids

    if prefer_single and len(result) > 1 and len(anchor_ids) == 1:
        anchor = next(iter(anchor_ids))
        ranked = sorted(
            result,
            key=lambda nid: -max(
                _edge_prob(graph, anchor, nid, relation),
                _edge_prob(graph, nid, anchor, _inverse_relation(relation)),
            ),
        )
        result = {ranked[0]}

    return result, edge_triples, f"prob:{mode}"


def _inverse_relation(rel: str) -> str:
    inv = {
        "behind": "front_of",
        "front_of": "behind",
        "left_of": "right_of",
        "right_of": "left_of",
    }
    return inv.get(rel, rel)
