"""Counterfactual visibility and occlusion change prediction."""

from __future__ import annotations

import copy
from typing import Any, Dict, List

from graphspar3d.core.scene_graph_io import build_node_index, node_label
from graphspar3d.explain.counterfactual.node_removal import remove_node
from graphspar3d.explain.counterfactual.scene_mutation import diff_graphs, move_node


def predict_visibility_on_removal(graph: dict, subject_filters: dict) -> Dict[str, Any]:
    """If subject is removed, which objects become more visible?"""
    from graphspar3d.explain.counterfactual.scene_mutation import _resolve_node

    subject_id = _resolve_node(graph, subject_filters)
    if not subject_id:
        return {"subject": None, "visibility_gained": [], "answer": "none"}
    cf = remove_node(graph, subject_id)
    diff = diff_graphs(graph, cf)
    gained = diff.get("visibility_gained", [])
    return {
        "subject_id": subject_id,
        "visibility_gained": gained,
        "visibility_lost": diff.get("visibility_lost", []),
        "answer": ", ".join(gained) if gained else "none",
    }


def predict_occlusion_behind_move(
    graph: dict,
    subject_filters: dict,
    direction: str = "left",
) -> Dict[str, Any]:
    """If subject moves left/right, what is behind it after the move?"""
    from graphspar3d.explain.counterfactual.scene_mutation import _resolve_node
    from graphspar3d.psg3d.graph.relation_recompute import recompute_spatial_edges

    subject_id = _resolve_node(graph, subject_filters)
    if not subject_id:
        return {"subject": None, "behind": [], "answer": "none"}

    idx = build_node_index(graph)
    node = idx[subject_id]
    ref_id = max(
        idx,
        key=lambda n: float(idx[n]["centroid"][0]) if direction == "left" else -float(idx[n]["centroid"][0]),
    )
    rel = "left_of" if direction == "left" else "right_of"
    cf = move_node(graph, subject_id, rel, ref_id)
    cf = recompute_spatial_edges(cf)
    cf_idx = build_node_index(cf)
    behind = []
    for e in cf.get("edges", []):
        if e.get("source") == subject_id and e.get("relation") == "behind":
            tgt = cf_idx.get(e["target"])
            if tgt:
                behind.append(node_label(tgt))
    return {
        "subject_id": subject_id,
        "direction": direction,
        "behind_after_move": behind,
        "answer": ", ".join(behind) if behind else "none",
    }


def build_counterfactual_report(graph: dict, scenarios: List[dict]) -> dict:
    """Run a list of counterfactual scenarios and collect results."""
    results = []
    for sc in scenarios:
        kind = sc.get("type", "visibility_on_removal")
        if kind == "visibility_on_removal":
            out = predict_visibility_on_removal(graph, sc.get("subject", {}))
        elif kind == "occlusion_behind_move":
            out = predict_occlusion_behind_move(
                graph, sc.get("subject", {}), direction=sc.get("direction", "left"),
            )
        else:
            out = {"error": f"unknown scenario type {kind}"}
        results.append({"scenario": sc, "result": out})
    return {"scenarios": results, "num_scenarios": len(results)}
