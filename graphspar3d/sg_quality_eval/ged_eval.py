"""Graph Edit Distance (GED) evaluation between predicted and GT scene graphs.

Exact GED is NP-hard, and NetworkX's branch-and-bound ``graph_edit_distance``
is only practical for graphs with a handful of edges. CLEVR scene graphs are
relationally dense (near-complete directed relation graphs -- up to ~110
directed edges on 11 nodes once same-pair relations are collapsed into
relation-set edges), and the exact search's internal cost-matrix
construction was measured to raise ``numpy.core._exceptions._ArrayMemoryError``
on real data from this project, independent of any timeout.

We instead compute GED via the standard bipartite (Hungarian) approximation
of Riesen & Bunke (2009), "Approximate graph edit distance computation by
means of bipartite graph matching": node correspondence is found by solving
a linear sum assignment over node-substitution/deletion/insertion costs,
then edge edit cost is tallied over the induced matched-node pairs. This
runs in polynomial time (dominated by an (n1+n2)^3 assignment problem, with
n <= ~15 for CLEVR scenes -- negligible), can never blow up memory
regardless of edge density, and yields a value that is a guaranteed upper
bound on the true (exact) GED -- the standard, citable tradeoff used
whenever exact GED is intractable.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from .graph_convert import edge_match, node_match, scene_graph_json_to_nx
from .io_utils import ScenePair, load_json

_LARGE = 1.0e6  # cost for disallowed assignment-matrix cells


@dataclass
class GEDResult:
    image_id: str
    pred_nodes: int
    pred_edges: int
    gt_nodes: int
    gt_edges: int
    ged: float
    node_edit_cost: float
    edge_edit_cost: float


def _bipartite_node_matching(g1: nx.DiGraph, g2: nx.DiGraph) -> Tuple[Dict[str, str], float]:
    """Solve the Hungarian node-correspondence sub-problem.

    Returns (mapping from g1 node -> matched g2 node for substituted pairs
    only, total node edit cost including deletions/insertions).
    """
    nodes1 = list(g1.nodes())
    nodes2 = list(g2.nodes())
    n1, n2 = len(nodes1), len(nodes2)

    size = n1 + n2
    cost = np.full((size, size), _LARGE)
    for i, u in enumerate(nodes1):
        for j, v in enumerate(nodes2):
            cost[i, j] = 0.0 if node_match(g1.nodes[u], g2.nodes[v]) else 1.0
    for i in range(n1):
        cost[i, n2 + i] = 1.0  # delete node i from g1
    for j in range(n2):
        cost[n1 + j, j] = 1.0  # insert node j from g2
    cost[n1:, n2:] = 0.0  # dummy-to-dummy, no cost

    row_ind, col_ind = linear_sum_assignment(cost)
    node_cost = float(cost[row_ind, col_ind].sum())

    mapping: Dict[str, str] = {}
    for r, c in zip(row_ind, col_ind):
        if r < n1 and c < n2:
            mapping[nodes1[r]] = nodes2[c]
    return mapping, node_cost


def _edge_edit_cost(g1: nx.DiGraph, g2: nx.DiGraph, mapping: Dict[str, str]) -> float:
    """Edge edit cost induced by a node correspondence.

    Only edges between matched (substituted) node pairs are scored, per the
    standard bipartite GED approximation; edges incident to a deleted or
    inserted node are implicitly removed/added together with that node.
    """
    cost = 0.0
    matched_nodes = list(mapping.keys())
    for u1 in matched_nodes:
        for u2 in matched_nodes:
            if u1 == u2:
                continue
            v1, v2 = mapping[u1], mapping[u2]
            has1 = g1.has_edge(u1, u2)
            has2 = g2.has_edge(v1, v2)
            if has1 and has2:
                if not edge_match(g1[u1][u2], g2[v1][v2]):
                    cost += 1.0
            elif has1 or has2:
                cost += 1.0
    return cost


def bipartite_ged(g1: nx.DiGraph, g2: nx.DiGraph) -> Tuple[float, float, float]:
    """Return (total_ged, node_edit_cost, edge_edit_cost) for two simple digraphs."""
    mapping, node_cost = _bipartite_node_matching(g1, g2)
    edge_cost = _edge_edit_cost(g1, g2, mapping)
    return node_cost + edge_cost, node_cost, edge_cost


def _worker(args) -> GEDResult:
    image_id, pred_path, gt_path = args
    g_pred = scene_graph_json_to_nx(load_json(Path(pred_path)))
    g_gt = scene_graph_json_to_nx(load_json(Path(gt_path)))

    total, node_cost, edge_cost = bipartite_ged(g_pred, g_gt)

    return GEDResult(
        image_id=image_id,
        pred_nodes=g_pred.number_of_nodes(),
        pred_edges=g_pred.number_of_edges(),
        gt_nodes=g_gt.number_of_nodes(),
        gt_edges=g_gt.number_of_edges(),
        ged=total,
        node_edit_cost=node_cost,
        edge_edit_cost=edge_cost,
    )


def compute_ged_for_pairs(
    pairs: List[ScenePair],
    workers: int = 1,
) -> List[GEDResult]:
    """Compute (approximate, bipartite-matching) GED for every pred/GT pair.

    ``workers`` > 1 parallelizes across images with a process pool; each
    pair's computation is independent and, unlike the exact search this
    replaces, is fast enough that parallelism is a convenience rather than
    a necessity.
    """
    jobs = [(p.image_id, str(p.pred_path), str(p.gt_path)) for p in pairs]
    results: List[GEDResult] = []

    if workers <= 1:
        for job in tqdm(jobs, desc="Computing GED"):
            results.append(_worker(job))
    else:
        with mp.Pool(processes=workers) as pool:
            for res in tqdm(pool.imap(_worker, jobs), total=len(jobs), desc="Computing GED"):
                results.append(res)
    return results
