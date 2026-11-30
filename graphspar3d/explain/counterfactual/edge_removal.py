"""Counterfactual edge removal experiments."""

from __future__ import annotations

import copy
from typing import List


def remove_edge(graph: dict, source: str, target: str, relation: str) -> dict:
    """Return deep copy of graph with one edge removed."""
    g = copy.deepcopy(graph)
    g["edges"] = [
        e for e in g.get("edges", [])
        if not (e["source"] == source and e["target"] == target and e["relation"] == relation)
    ]
    g["num_edges"] = len(g["edges"])
    return g


def run_edge_removal_tests(
    graph: dict,
    edge_triples: List[List[str]],
    question: str,
    original_answer: str,
) -> List[dict]:
    """Remove each evidence edge and re-run reasoning."""
    from graphspar3d.symgrap.graph_reasoner import GraphReasoner

    results: List[dict] = []
    for triple in edge_triples:
        if len(triple) < 3:
            continue
        src, tgt, rel = triple[0], triple[1], triple[2]
        modified = remove_edge(graph, src, tgt, rel)
        reasoner = GraphReasoner(modified)
        answer_dict, _ = reasoner.reason(question)
        new_answer = answer_dict["answer"]
        results.append({
            "removed_edge": {"source": src, "target": tgt, "relation": rel},
            "original_answer": original_answer,
            "counterfactual_answer": new_answer,
            "answer_changed": new_answer.lower() != original_answer.lower(),
            "causal_score": 1.0 if new_answer.lower() != original_answer.lower() else 0.0,
        })
    return results
