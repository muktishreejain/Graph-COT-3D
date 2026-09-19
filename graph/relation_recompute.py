"""Re-derive spatial edges from node geometry (shared by factual + counterfactual graphs).

Supports two backends:
  - heuristic (default, unchanged): sign-comparison on raw centroid
    coordinates, via `_dense_directional_edges_for_ordered_pair`.
  - OrdSpaR (opt-in via `ordspar_context`): re-runs the trainable graph
    learner (NodeEncoder -> EdgeEncoder -> RelationAwareGraphTransformer ->
    OrdinalHead) on cached, frozen-perception object features and
    deterministically decodes the result. SAM2/VGGT/DINOv2 are never
    invoked here — only the trainable graph learner and the symbolic
    decoder run, per the OrdSpaR counterfactual design (Stage 4/7).
"""

from __future__ import annotations

import copy
import dataclasses
import math
from itertools import permutations
from typing import TYPE_CHECKING, Optional

from graph.scene_graph_builder import SceneGraphRelationConfig, _dense_directional_edges_for_ordered_pair

if TYPE_CHECKING:
    from ordspar.model import OrdSpaRSceneGraphModel
    from ordspar.node_encoder import ObjectFeatureBundle
    from ordspar.symbolic_decoder import SymbolicDecoderConfig

_SPATIAL_RELATIONS = frozenset({
    "left_of", "right_of", "front_of", "behind", "occluded_by", "near", "occludes",
})


@dataclasses.dataclass
class OrdSpaRRecomputeContext:
    """Everything `recompute_spatial_edges` needs to re-run the OrdSpaR
    graph learner instead of the raw heuristic: the trained model, the
    scene's cached (frozen-perception) object bundles keyed by node id, and
    the image dimensions used to build them. Constructed once per scene by
    the caller (e.g. `pipeline/stage05_scene_graph.py` when
    `backend="ordspar"`) and threaded through `move_node` /
    `run_counterfactual_query`."""

    model: "OrdSpaRSceneGraphModel"
    bundles_by_id: "dict[str, ObjectFeatureBundle]"
    image_width: float
    image_height: float
    decoder_config: "Optional[SymbolicDecoderConfig]" = None


def recompute_spatial_edges(
    graph: dict,
    cfg: Optional[SceneGraphRelationConfig] = None,
    ordspar_context: Optional[OrdSpaRRecomputeContext] = None,
) -> dict:
    """Return a copy of graph with lateral/depth edges rebuilt from centroids (all-pairs).

    `ordspar_context=None` (default) preserves the exact existing heuristic
    behavior. Passing a context switches to the OrdSpaR recompute path.
    """
    if ordspar_context is not None:
        return _recompute_spatial_edges_ordspar(graph, ordspar_context)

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


def _recompute_spatial_edges_ordspar(graph: dict, ctx: OrdSpaRRecomputeContext) -> dict:
    """OrdSpaR counterpart to the heuristic path above: sync any mutated
    centroids (e.g. from `counterfactual.scene_mutation.move_node`) back
    into the cached bundles, re-run the trainable graph learner on the
    whole scene (phi is context-dependent — no cheaper per-node update
    exists, see Stage 4), and deterministically decode only the
    directional relations."""
    g = copy.deepcopy(graph)
    node_index = {n["id"]: n for n in g.get("nodes", [])}
    g["edges"] = [e for e in g.get("edges", []) if e.get("relation") not in _SPATIAL_RELATIONS]

    updated_bundles = []
    for oid in node_index:
        bundle = ctx.bundles_by_id[oid]
        mutated_centroid = node_index[oid].get("centroid", list(bundle.centroid))
        updated_bundles.append(dataclasses.replace(bundle, centroid=mutated_centroid))

    directional_edges, _phi = ctx.model.recompute_directional_relations(
        updated_bundles, ctx.image_width, ctx.image_height, ctx.decoder_config,
    )

    new_edges = []
    for id_src, id_tgt, relation, conf in directional_edges:
        cs = node_index[id_src]["centroid"]
        ct = node_index[id_tgt]["centroid"]
        dist = math.sqrt(sum((float(cs[i]) - float(ct[i])) ** 2 for i in range(3)))
        new_edges.append({
            "source": id_src,
            "target": id_tgt,
            "relation": relation,
            "confidence": conf,
            "features": {"distance": dist},
        })

    g["edges"].extend(new_edges)
    g["num_nodes"] = len(g.get("nodes", []))
    g["num_edges"] = len(g["edges"])
    return g
