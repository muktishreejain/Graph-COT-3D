"""Structural graph statistics for scene graphs (predicted and ground truth).

All statistics are computed on the undirected, simple-graph projection of
the scene graph (relation direction/type collapsed) since these are
standard graph-theoretic descriptors of scene complexity, not of relational
semantics (which the GED and consistency metrics already cover).

Average shortest path length and diameter are only defined for connected
graphs; for disconnected graphs they are computed on the largest connected
component (LCC) and reported alongside the component count so the reader
knows the caveat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import networkx as nx

from .graph_convert import scene_graph_json_to_nx, to_undirected_simple


@dataclass
class GraphStatsResult:
    image_id: str
    source: str  # "pred" or "gt"
    num_nodes: int
    num_edges: int
    avg_degree: float
    density: float
    connected_components: int
    avg_shortest_path_length: float  # on largest connected component
    diameter: float  # on largest connected component
    clustering_coefficient: float


def compute_graph_stats(image_id: str, graph_json: dict, source: str) -> GraphStatsResult:
    g = to_undirected_simple(scene_graph_json_to_nx(graph_json))
    n = g.number_of_nodes()
    m = g.number_of_edges()

    avg_degree = (2.0 * m / n) if n > 0 else 0.0
    density = nx.density(g) if n > 1 else 0.0
    components = list(nx.connected_components(g))
    num_components = len(components) if n > 0 else 0
    clustering = nx.average_clustering(g) if n > 0 else 0.0

    if components:
        lcc_nodes = max(components, key=len)
        lcc = g.subgraph(lcc_nodes)
    else:
        lcc = g

    if lcc.number_of_nodes() > 1:
        avg_spl = nx.average_shortest_path_length(lcc)
        diameter = float(nx.diameter(lcc))
    else:
        avg_spl = 0.0
        diameter = 0.0

    return GraphStatsResult(
        image_id=image_id,
        source=source,
        num_nodes=n,
        num_edges=m,
        avg_degree=avg_degree,
        density=density,
        connected_components=num_components,
        avg_shortest_path_length=avg_spl,
        diameter=diameter,
        clustering_coefficient=clustering,
    )


def compute_graph_stats_for_pairs(
    pairs, pred_graphs: Dict[str, dict], gt_graphs: Dict[str, dict]
) -> List[GraphStatsResult]:
    results: List[GraphStatsResult] = []
    for p in pairs:
        results.append(compute_graph_stats(p.image_id, pred_graphs[p.image_id], "pred"))
        results.append(compute_graph_stats(p.image_id, gt_graphs[p.image_id], "gt"))
    return results
