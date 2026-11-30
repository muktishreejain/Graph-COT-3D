"""kNN pruning in the scene-graph builder only affects `near` edges.

Directional edges (left_of / right_of / front_of / behind) are dense all-pairs in GraphSpaR3D and
must never be pruned. An earlier version of this test targeted `_prune_knn_spatial_edges`, which
pruned directional edges; that behaviour was removed in favour of dense directional edges.
"""

from __future__ import annotations

import networkx as nx

from graphspar3d.psg3d.graph.scene_graph_builder import _prune_knn_near_edges


def _graph() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    for i in range(5):
        G.add_node(f"n{i}")
    for j in range(1, 5):
        G.add_edge("n0", f"n{j}", relation="near", distance=float(j), confidence=0.9)
        G.add_edge("n0", f"n{j}", relation="left_of", distance=float(j), confidence=0.9)
    return G


def _relations(G: nx.MultiDiGraph, node: str, relation: str) -> list[str]:
    return sorted(v for _, v, d in G.out_edges(node, data=True) if d["relation"] == relation)


def test_knn_prune_keeps_k_nearest_near_edges():
    G = _graph()
    removed = _prune_knn_near_edges(G, k=2)
    assert removed == 2
    assert _relations(G, "n0", "near") == ["n1", "n2"]  # the two smallest distances survive


def test_knn_prune_never_removes_directional_edges():
    G = _graph()
    _prune_knn_near_edges(G, k=1)
    assert _relations(G, "n0", "left_of") == ["n1", "n2", "n3", "n4"]


def test_knn_prune_disabled_for_non_positive_k():
    G = _graph()
    assert _prune_knn_near_edges(G, k=0) == 0
    assert G.number_of_edges() == 8
