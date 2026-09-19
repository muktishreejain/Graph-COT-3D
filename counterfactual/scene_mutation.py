"""Counterfactual graph world-model: remove/move nodes and diff graphs."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from core.scene_graph_io import build_node_index, filter_nodes, node_label
from counterfactual.node_removal import remove_node
from graph.relation_recompute import recompute_spatial_edges
from graph.scene_graph_builder import SceneGraphRelationConfig

if TYPE_CHECKING:
    from graph.relation_recompute import OrdSpaRRecomputeContext

_EPS = 0.06


def move_node(
    graph: dict,
    node_id: str,
    target_rel: str,
    ref_id: str,
    cfg: Optional[SceneGraphRelationConfig] = None,
    ordspar_context: Optional["OrdSpaRRecomputeContext"] = None,
) -> dict:
    """Set node centroid so target_rel(node, ref) holds, then recompute edges.

    `ordspar_context=None` (default) preserves existing behavior exactly
    (heuristic recompute). Pass a context (built from the scene's cached
    OrdSpaR bundles + model, see `graph.relation_recompute.OrdSpaRRecomputeContext`)
    to recompute the moved graph's relations with OrdSpaR instead.
    """
    cfg = cfg or SceneGraphRelationConfig()
    g = copy.deepcopy(graph)
    idx = build_node_index(g)
    if node_id not in idx or ref_id not in idx:
        return g
    node = idx[node_id]
    ref = idx[ref_id]
    c = list(node["centroid"])
    rc = ref["centroid"]
    rel = target_rel.replace("in_front_of", "front_of")
    if rel == "behind":
        c[2] = float(rc[2]) + cfg.depth_threshold + _EPS
    elif rel in ("front_of",):
        c[2] = float(rc[2]) - cfg.depth_threshold - _EPS
    elif rel == "right_of":
        c[0] = float(rc[0]) + cfg.lateral_threshold + _EPS
    elif rel == "left_of":
        c[0] = float(rc[0]) - cfg.lateral_threshold - _EPS
    elif rel == "above":
        c[1] = float(rc[1]) - _EPS
    elif rel == "below":
        c[1] = float(rc[1]) + _EPS
    node["centroid"] = c
    return recompute_spatial_edges(g, cfg, ordspar_context=ordspar_context)


def diff_graphs(factual: dict, counterfactual: dict) -> dict:
    """Symmetric edge diff plus visibility deltas."""
    def edge_key(e: dict) -> tuple:
        return (e["source"], e["target"], e.get("relation", ""))

    fact_edges = {edge_key(e): e for e in factual.get("edges", [])}
    cf_edges = {edge_key(e): e for e in counterfactual.get("edges", [])}

    added = [cf_edges[k] for k in cf_edges if k not in fact_edges]
    removed = [fact_edges[k] for k in fact_edges if k not in cf_edges]
    changed = []
    for k in fact_edges:
        if k in cf_edges and fact_edges[k].get("confidence") != cf_edges[k].get("confidence"):
            changed.append({"before": fact_edges[k], "after": cf_edges[k]})

    fact_idx = build_node_index(factual)
    cf_idx = build_node_index(counterfactual)
    visibility_gained: List[str] = []
    visibility_lost: List[str] = []
    for nid, nd in cf_idx.items():
        if nid not in fact_idx:
            continue
        fv = float(fact_idx[nid].get("visibility", 0))
        cv = float(nd.get("visibility", 0))
        label = node_label(nd)
        if cv > fv + 0.05:
            visibility_gained.append(label)
        elif fv > cv + 0.05:
            visibility_lost.append(label)

    occluder_removed: List[str] = []
    for e in removed:
        if e.get("relation") == "occluded_by":
            tgt = fact_idx.get(e["target"], {})
            occluder_removed.append(node_label(tgt))

    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "visibility_gained": visibility_gained,
        "visibility_lost": visibility_lost,
        "occlusion_edges_removed": occluder_removed,
    }


def _resolve_node(graph: dict, filters: dict) -> Optional[str]:
    ids = filter_nodes(graph, filters)
    if len(ids) == 1:
        return next(iter(ids))
    if not ids:
        return None
    idx = build_node_index(graph)
    return max(ids, key=lambda n: float(idx[n].get("confidence", {}).get("existence", 0.5)))


def run_counterfactual_query(
    graph: dict,
    params: dict,
    node_index: Optional[dict] = None,
    ordspar_context: Optional["OrdSpaRRecomputeContext"] = None,
) -> str:
    """Execute counterfactual operator bundle and return verbalizable answer.

    `ordspar_context=None` (default) preserves existing behavior exactly.
    """
    action = params.get("action", "remove")
    subject_filters = params.get("subject", {})
    ref_filters = params.get("reference", {})
    metric = params.get("metric", "")

    subject_id = _resolve_node(graph, subject_filters)
    if not subject_id:
        return "none"

    cf_graph = graph
    if action == "remove":
        cf_graph = remove_node(graph, subject_id)
    elif action == "move":
        ref_id = _resolve_node(graph, ref_filters)
        if not ref_id:
            return "none"
        cf_graph = move_node(
            graph, subject_id, params.get("relation", "behind"), ref_id,
            ordspar_context=ordspar_context,
        )
        cf_graph = recompute_spatial_edges(cf_graph, ordspar_context=ordspar_context)
    else:
        cf_graph = remove_node(graph, subject_id)

    diff = diff_graphs(graph, cf_graph)

    if metric == "rightmost":
        idx = build_node_index(cf_graph)
        if not idx:
            return "none"
        best = max(idx, key=lambda n: float(idx[n]["centroid"][0]))
        return node_label(idx[best])

    if params.get("query") == "visibility_gained":
        gained = diff.get("visibility_gained", [])
        return ", ".join(gained) if gained else "none"

    if params.get("query") == "occlusion_removed":
        labels = diff.get("occlusion_edges_removed", [])
        return ", ".join(labels) if labels else "none"

    if params.get("query") == "relations_changed":
        parts = []
        for e in diff.get("added", []):
            parts.append(f"+{e['source']}-{e['relation']}->{e['target']}")
        for e in diff.get("removed", []):
            parts.append(f"-{e['source']}-{e['relation']}->{e['target']}")
        return "; ".join(parts) if parts else "none"

    return "none"
