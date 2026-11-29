"""Conversion of raw scene graph JSON dicts into NetworkX graphs.

A scene graph JSON has ``nodes`` (objects with color/shape/material/size
attributes) and ``edges`` (directed spatial relations such as ``left_of``,
``front_of``, ``occludes``). Because a single (source, target) pair can carry
more than one relation (e.g. both ``right_of`` and ``front_of``), edges are
collapsed into a simple ``DiGraph`` where each directed pair stores the *set*
of relation labels between it. This keeps the graph compatible with
``networkx.graph_edit_distance`` (which operates on simple graphs) while
losing no relational information.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Set

import networkx as nx

NODE_ATTRS = ("color", "shape", "material", "size")


def _node_key(node: dict) -> str:
    return str(node.get("id"))


def scene_graph_json_to_nx(graph: dict) -> nx.DiGraph:
    """Build a simple directed NetworkX graph from a scene graph JSON dict.

    Node attributes: color, shape, material, size (missing -> "unknown").
    Edge attribute ``relations``: frozenset of relation labels seen between
    that ordered (source, target) pair (duplicates collapse, contradictions
    are preserved as multiple labels on the same edge).
    """
    g = nx.DiGraph()
    for node in graph.get("nodes", []):
        nid = _node_key(node)
        attrs = {key: str(node.get(key, "unknown")).lower() for key in NODE_ATTRS}
        g.add_node(nid, **attrs)

    for edge in graph.get("edges", []):
        src, tgt = str(edge.get("source")), str(edge.get("target"))
        relation = str(edge.get("relation", "unknown"))
        if src not in g:
            g.add_node(src, **{k: "unknown" for k in NODE_ATTRS})
        if tgt not in g:
            g.add_node(tgt, **{k: "unknown" for k in NODE_ATTRS})
        if g.has_edge(src, tgt):
            g[src][tgt]["relations"] = frozenset(g[src][tgt]["relations"] | {relation})
        else:
            g.add_edge(src, tgt, relations=frozenset({relation}))
    return g


def node_match(n1: dict, n2: dict) -> bool:
    """Two nodes match iff their color/shape/material/size attributes agree.

    An attribute equal to "unknown" on either side is treated as missing
    information rather than a value to compare -- it is skipped rather than
    counted as a mismatch. Otherwise an attribute the perception pipeline
    never predicts for a given run (e.g. material classification disabled
    or failed, confidence 0.0 for every node) would auto-fail every node
    comparison regardless of how correct the predicted shape/color/position
    actually are, silently dominating the edit distance with a constant
    per-node penalty that has nothing to do with scene graph quality.
    """
    for k in NODE_ATTRS:
        v1, v2 = n1.get(k, "unknown"), n2.get(k, "unknown")
        if v1 == "unknown" or v2 == "unknown":
            continue
        if v1 != v2:
            return False
    return True


def edge_match(e1: dict, e2: dict) -> bool:
    """Two edges match iff their relation label sets are identical."""
    return frozenset(e1.get("relations", ())) == frozenset(e2.get("relations", ()))


def to_undirected_simple(g: nx.DiGraph) -> nx.Graph:
    """Collapse a directed relation graph into a plain undirected simple graph.

    Used for structural statistics (density, components, clustering, shortest
    paths) where relation direction/type is not relevant.
    """
    ug = nx.Graph()
    ug.add_nodes_from(g.nodes())
    for u, v in g.edges():
        ug.add_edge(u, v)
    return ug
