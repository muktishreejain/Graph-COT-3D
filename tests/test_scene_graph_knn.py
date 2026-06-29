"""Tests for KNN spatial edge pruning."""

from __future__ import annotations

import bootstrap  # noqa: F401

import networkx as nx

from graph.scene_graph_builder import _prune_knn_spatial_edges


def test_knn_prune_reduces_edge_count():
    G = nx.MultiDiGraph()
    for i in range(5):
        G.add_node(f"n{i}")
    # n0 has 4 spatial edges — keep only 2
    for j in range(1, 5):
        G.add_edge("n0", f"n{j}", relation="left_of", distance=float(j), confidence=0.9)
    removed = _prune_knn_spatial_edges(G, k=2)
    assert removed == 2
    assert G.out_degree("n0") == 2
