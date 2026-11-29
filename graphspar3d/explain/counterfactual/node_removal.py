"""Counterfactual node removal experiments."""

from __future__ import annotations

import copy
from typing import List

from graphspar3d.core.scene_graph_io import build_node_index, node_label


def remove_node(graph: dict, node_id: str) -> dict:
    """Return deep copy of graph with node and connected edges removed."""
    g = copy.deepcopy(graph)
    g["nodes"] = [n for n in g.get("nodes", []) if n["id"] != node_id]
    g["edges"] = [
        e for e in g.get("edges", [])
        if e["source"] != node_id and e["target"] != node_id
    ]
    g["num_nodes"] = len(g["nodes"])
    g["num_edges"] = len(g["edges"])
    return g


def run_node_removal_tests(
    graph: dict,
    node_ids: List[str],
    question: str,
    original_answer: str,
) -> List[dict]:
    """Remove each evidence node and re-run reasoning."""
    from graphspar3d.symgrap.graph_reasoner import GraphReasoner

    node_index = build_node_index(graph)
    results: List[dict] = []

    for nid in node_ids:
        modified = remove_node(graph, nid)
        reasoner = GraphReasoner(modified)
        answer_dict, _ = reasoner.reason(question)
        new_answer = answer_dict["answer"]
        results.append({
            "removed_node": nid,
            "removed_label": node_label(node_index.get(nid, {"id": nid})),
            "original_answer": original_answer,
            "counterfactual_answer": new_answer,
            "answer_changed": new_answer.lower() != original_answer.lower(),
            "causal_score": 1.0 if new_answer.lower() != original_answer.lower() else 0.0,
        })
    return results
