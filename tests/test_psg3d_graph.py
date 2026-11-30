"""3DPSG: object lifting, node/edge confidence, dense directional edges, occlusion, relation probabilities.

Each test checks one formula from Section 3.2 of the paper (see docs/methodology.md).
"""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pytest

from graphspar3d.psg3d.graph.relation_probs import (
    enrich_scene_graph_with_relation_probs,
    relation_probs_from_scores,
    relation_scores_from_geometry,
)
from graphspar3d.psg3d.graph.scene_graph_builder import _node_pair_confidence
from graphspar3d.utils.geometry_filter import compute_geometry_stats, existence_confidence, filter_depth_outliers
from graphspar3d.utils.occlusion_edges import add_nearest_behind_occlusion_edges, nearest_behind_occlusion_pairs
from tests.synthetic_scene import make_graph, make_nodes

DIRECTIONAL = {"left_of", "right_of", "front_of", "behind"}
INVERSE = {"left_of": "right_of", "right_of": "left_of", "front_of": "behind", "behind": "front_of"}


# ---------------------------------------------------------------- object lifting (Eq. 1-2)
def test_depth_outliers_outside_q5_q95_are_removed():
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.normal(size=1000), rng.normal(size=1000), np.linspace(0.0, 1.0, 1000)])
    kept = filter_depth_outliers(pts)
    lo, hi = np.percentile(pts[:, 2], [5, 95])
    assert kept[:, 2].min() >= lo and kept[:, 2].max() <= hi
    assert 0.88 * len(pts) <= len(kept) <= 0.92 * len(pts)


def test_geometry_reliability_formula():
    pts = np.array([[0.0, 0.0, z] for z in (0.0, 0.1, 0.2, 0.3)])
    stats = compute_geometry_stats(pts)
    expected = float(np.clip(1.0 - np.std(pts[:, 2]) / 0.15, 0.0, 1.0))
    assert stats["geometry_reliability"] == pytest.approx(expected, abs=1e-4)  # stored rounded to 4 d.p.
    assert stats["centroid"] == pytest.approx([0.0, 0.0, 0.15])
    assert stats["extent"] == pytest.approx([0.0, 0.0, 0.3])


@pytest.mark.parametrize("points,area,sam", [(0, 0, 0.0), (1000, 1500, 0.9), (5000, 9000, 1.0)])
def test_existence_confidence_formula(points, area, sam):
    expected = 0.4 * min(1, points / 2000) + 0.3 * min(1, area / 3000) + 0.3 * sam
    assert existence_confidence(points, area, sam) == pytest.approx(expected, abs=1e-4)


# ---------------------------------------------------------------- edges
def test_edge_confidence_formula():
    a = {"confidence": {"geometry": 0.9, "existence": 0.6}}
    b = {"confidence": {"geometry": 0.7, "existence": 0.8}}
    assert _node_pair_confidence(a, b) == pytest.approx(0.55 * 0.7 + 0.45 * 0.6)


def test_dense_directional_edges_follow_centroid_signs():
    graph = make_graph()
    nodes = {n["id"]: n for n in graph["nodes"]}
    spatial = [e for e in graph["edges"] if e["relation"] in DIRECTIONAL]
    # synthetic objects have distinct x and z, so every ordered pair gets one lateral + one depth edge
    n = len(nodes)
    assert len(spatial) == 2 * n * (n - 1)
    for e in spatial:
        cs, ct = nodes[e["source"]]["centroid"], nodes[e["target"]]["centroid"]
        expected = {
            "left_of": cs[0] < ct[0], "right_of": cs[0] > ct[0],
            "front_of": cs[2] < ct[2], "behind": cs[2] > ct[2],
        }[e["relation"]]
        assert expected, e


def test_directional_edges_are_antisymmetric():
    edges = {(e["source"], e["target"], e["relation"]) for e in make_graph()["edges"]}
    for s, t, r in list(edges):
        if r in INVERSE:
            assert (t, s, INVERSE[r]) in edges
            assert (s, t, INVERSE[r]) not in edges


# ---------------------------------------------------------------- occlusion
def _nx_graph() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    graph = make_graph()
    for n in graph["nodes"]:
        G.add_node(n["id"], **n)
    for e in graph["edges"]:
        G.add_edge(e["source"], e["target"], relation=e["relation"], confidence=e["confidence"])
    return G


def test_nearest_behind_occlusion_rule():
    G = _nx_graph()
    pairs = dict(nearest_behind_occlusion_pairs(G))
    for occluder, occluded in pairs.items():
        zi = G.nodes[occluder]["centroid"][2]
        behind = [j for j in G.nodes if G.nodes[j]["centroid"][2] > zi]
        assert occluded in behind

        def centre(nid):
            b = G.nodes[nid]["bbox"]
            return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

        ci = centre(occluder)
        dist = {j: np.hypot(ci[0] - centre(j)[0], ci[1] - centre(j)[1]) for j in behind}
        assert occluded == min(dist, key=dist.get)
    # the farthest object occludes nothing
    farthest = max(G.nodes, key=lambda j: G.nodes[j]["centroid"][2])
    assert farthest not in pairs


def test_occlusion_edges_are_added_in_both_directions():
    G = _nx_graph()
    added = add_nearest_behind_occlusion_edges(G)
    occ = [(u, v, d["relation"]) for u, v, d in G.edges(data=True) if d["relation"] in ("occludes", "occluded_by")]
    assert added == len(occ) and added % 2 == 0
    for u, v, r in occ:
        other = "occluded_by" if r == "occludes" else "occludes"
        assert (v, u, other) in occ


# ---------------------------------------------------------------- relation probabilities (Eq. 4, optional mode)
def test_relation_probabilities_are_a_distribution():
    a, b = make_nodes()[0], make_nodes()[2]  # red cube (left, front) vs blue cylinder (right, behind)
    probs = relation_probs_from_scores(relation_scores_from_geometry(a, b))
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert all(p >= 0 for p in probs.values())
    assert max(("left_of", "right_of"), key=lambda r: probs.get(r, 0.0)) == "left_of"


def test_enrich_attaches_probabilities_to_every_edge():
    enriched = enrich_scene_graph_with_relation_probs(make_graph())
    assert all("relation_probs" in e for e in enriched["edges"])


def test_recompute_is_deterministic():
    g1, g2 = make_graph(), make_graph()
    key = lambda g: sorted((e["source"], e["target"], e["relation"], e["confidence"]) for e in g["edges"])  # noqa: E731
    assert key(g1) == key(g2)
    assert all(isinstance(c, float) for _, _, _, c in key(g1))
    assert list(itertools.islice(key(g1), 1))
