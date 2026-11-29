"""Re-derive spatial edges from node geometry (shared by factual + counterfactual graphs).

Edges are rebuilt for every ordered node pair by sign comparison on the node centroids
(`_dense_directional_edges_for_ordered_pair`), exactly as during scene-graph construction.
"""

from __future__ import annotations

import copy
import math
from itertools import permutations
from typing import Optional

from graphspar3d.psg3d.graph.scene_graph_builder import SceneGraphRelationConfig, _dense_directional_edges_for_ordered_pair

_SPATIAL_RELATIONS = frozenset({
    "left_of", "right_of", "front_of", "behind", "occluded_by", "near", "occludes",
})


def recompute_spatial_edges(
    graph: dict,
    cfg: Optional[SceneGraphRelationConfig] = None,
) -> dict:
    """Return a copy of graph with lateral/depth edges rebuilt from centroids (all-pairs)."""
    g = copy.deepcopy(graph)
    cfg = cfg or SceneGraphRelationConfig()
    node_index = {n["id"]: n for n in g.get("nodes", [])}

    g["edges"] = [
        e for e in g.get("edges", [])
        if e.get("relation") not in _SPATIAL_RELATIONS
    ]

    new_edges = []
    ids = list(node_index.keys())
    for id_src, id_tgt in permutations(ids, 2):
        node_src, node_tgt = node_index[id_src], node_index[id_tgt]
        cs, ct = node_src["centroid"], node_tgt["centroid"]
        dist = math.sqrt(sum((float(cs[i]) - float(ct[i])) ** 2 for i in range(3)))
        features = {"distance": dist}
        for src, tgt, rel, conf in _dense_directional_edges_for_ordered_pair(
            id_src, id_tgt, node_src, node_tgt, cfg,
        ):
            new_edges.append({
                "source": src,
                "target": tgt,
                "relation": rel,
                "confidence": conf,
                "features": features,
            })

    g["edges"].extend(new_edges)
    g["num_nodes"] = len(g.get("nodes", []))
    g["num_edges"] = len(g["edges"])
    return g
