"""
OrdSpaR — Symbolic Decoder
============================
Deterministically converts OrdSpaR's learned outputs (ordinal potentials,
attribute logits, visibility scores, occlusion probabilities) into the
exact node/edge JSON schema produced today by
`graph.scene_graph_builder.SceneGraphBuilder.to_dict()`, so the symbolic
executor (`reasoning/graph_executor.py`, `core/scene_graph_io.py`) runs
unmodified.

`left_of`/`right_of`/`front_of`/`behind` are NEVER predicted directly —
they are derived here from `phi_lat`/`phi_depth` by the same
sign-comparison convention as the heuristic's
`_dense_directional_edges_for_ordered_pair` (+x = image-right, smaller z
= closer/front; all ordered pairs, never dropped by score), just with
learned potentials in place of raw centroid coordinates, plus a small
margin deadzone to absorb near-tie numerical noise.

Reuses existing pure-utility functions from `graph.scene_graph_builder`
wherever the task is generic post-processing rather than part of the
heuristic *relation-decision* logic being replaced:
    - `_compute_edge_features`         geometry edge features (distance,
                                        depth_difference, depth_gap,
                                        overlap_ratio, relative_angle);
                                        called with masks=None so its
                                        occlusion_score defaults to 0.0 and
                                        is then overwritten with OrdSpaR's
                                        learned occlusion score.
    - `_rebuild_label`                 size/color/shape -> canonical label
    - `_minimal_referring_expression`  is_unique_referent / min_referring_expression
    - `_logistic_relation_confidence`  offset/threshold/temperature -> confidence
    - `_node_pair_confidence`          per-edge confidence base

Fields this decoder does not own are left as schema-valid defaults
(matching `to_dict()`'s own `.get(key, default)` fallbacks) for Stage 7 to
overwrite with real upstream pipeline metadata: `mask_reliable`,
`shape_source`, `shape_reliable`, `on_ground`. Support relations
(`resting_on`/`supported_by`) are heuristic-only and unrelated to any
OrdSpaR head, so they are not emitted here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from graph.scene_graph_builder import (
    _compute_edge_features,
    _logistic_relation_confidence,
    _minimal_referring_expression,
    _node_pair_confidence,
    _rebuild_label,
)
from models.color_classifier import CLEVR_COLORS
from models.material_classifier import CLEVR_MATERIALS
from models.shape_classifier import CLEVR_SHAPES
from ordspar.heads import CLEVR_SIZES
from ordspar.node_encoder import ObjectFeatureBundle

_ATTRIBUTE_VOCABS: Dict[str, Sequence[str]] = {
    "shape": CLEVR_SHAPES,
    "color": CLEVR_COLORS,
    "material": CLEVR_MATERIALS,
    "size": CLEVR_SIZES,
}


@dataclass
class SymbolicDecoderConfig:
    """Deadzones/thresholds for turning continuous model outputs into
    discrete relations. `fully_visible_threshold`/`heavily_occluded_threshold`
    mirror `perception/visibility.py::compute_visibility_scores` (0.92/0.35);
    `visibility_uncertain_threshold` mirrors
    `SceneGraphRelationConfig.visibility_uncertain_threshold` (0.35)."""

    lateral_margin: float = 1e-3
    depth_margin: float = 1e-3
    relation_confidence_threshold: float = 0.05
    relation_confidence_temperature: float = 1.0
    occlusion_edge_threshold: float = 0.5
    fully_visible_threshold: float = 0.92
    heavily_occluded_threshold: float = 0.35
    visibility_uncertain_threshold: float = 0.35


def decode_attributes(attribute_logits: Dict[str, torch.Tensor]) -> List[Dict[str, object]]:
    """AttributeHead logits -> per-node decoded labels + confidences.

    Returns a list (one dict per node, in row order) with keys
    'shape'/'color'/'material'/'size' (decoded label strings) and
    'shape_confidence'/'color_confidence'/'material_confidence'/'size_confidence'
    (softmax max-probability).
    """
    num_nodes = next(iter(attribute_logits.values())).shape[0]
    out: List[Dict[str, object]] = [dict() for _ in range(num_nodes)]
    for attr_name, vocab in _ATTRIBUTE_VOCABS.items():
        probs = torch.softmax(attribute_logits[attr_name], dim=-1)
        conf, idx = probs.max(dim=-1)
        for row in range(num_nodes):
            out[row][attr_name] = vocab[int(idx[row])]
            out[row][f"{attr_name}_confidence"] = float(conf[row])
    return out


def decode_visibility(
    visibility_scores: torch.Tensor,
    config: Optional[SymbolicDecoderConfig] = None,
) -> List[Dict[str, object]]:
    """VisibilityHead scores -> per-node visibility fields, using the same
    fully/partially/heavily-occluded thresholds as the existing
    mask-based `perception/visibility.py` heuristic."""
    cfg = config or SymbolicDecoderConfig()
    out: List[Dict[str, object]] = []
    for score in visibility_scores.detach().cpu().tolist():
        out.append(
            {
                "visibility": score,
                "visibility_score": score,
                "fully_visible": score >= cfg.fully_visible_threshold,
                "partially_visible": cfg.heavily_occluded_threshold < score < cfg.fully_visible_threshold,
                "heavily_occluded": score <= cfg.heavily_occluded_threshold,
                "uncertain": score < cfg.visibility_uncertain_threshold,
            }
        )
    return out


def _edge_confidence(offset: float, cfg: SymbolicDecoderConfig, base_conf: float) -> float:
    """Blend the existing node-pair confidence heuristic with a logistic
    confidence in how decisively separated the two ordinal potentials are."""
    separation_conf = _logistic_relation_confidence(
        offset, cfg.relation_confidence_threshold, cfg.relation_confidence_temperature
    )
    return float(min(1.0, max(0.05, 0.5 * base_conf + 0.5 * separation_conf)))


def decode_directional_relations(
    phi: torch.Tensor,
    object_ids: Sequence[str],
    node_dicts: Dict[str, dict],
    config: Optional[SymbolicDecoderConfig] = None,
) -> List[Tuple[str, str, str, float]]:
    """Deterministically derive left_of/right_of/front_of/behind edges from
    learned ordinal potentials, for every ordered pair (all-pairs, never
    dropped by score, mirroring the heuristic being replaced).

    Args:
        phi: (N, 2) OrdinalHead output, columns [phi_lat, phi_depth].
        object_ids: object id for each row of `phi`, in order.
        node_dicts: id -> node dict, with a 'confidence' entry already
            populated (used only for `_node_pair_confidence`'s existing
            diagnostic confidence lookup — call this after attributes and
            existence confidence have been assembled onto each node dict).

    Returns:
        List of (source_id, target_id, relation, confidence) tuples.
    """
    cfg = config or SymbolicDecoderConfig()
    n = phi.shape[0]
    phi_lat = phi[:, 0].detach().cpu().tolist()
    phi_depth = phi[:, 1].detach().cpu().tolist()

    edges: List[Tuple[str, str, str, float]] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            id_src, id_tgt = object_ids[i], object_ids[j]
            base_conf = _node_pair_confidence(node_dicts[id_src], node_dicts[id_tgt])

            lat_offset = phi_lat[i] - phi_lat[j]
            if lat_offset < -cfg.lateral_margin:
                edges.append((id_src, id_tgt, "left_of", _edge_confidence(lat_offset, cfg, base_conf)))
            elif lat_offset > cfg.lateral_margin:
                edges.append((id_src, id_tgt, "right_of", _edge_confidence(lat_offset, cfg, base_conf)))

            depth_offset = phi_depth[i] - phi_depth[j]
            if depth_offset < -cfg.depth_margin:
                edges.append((id_src, id_tgt, "front_of", _edge_confidence(depth_offset, cfg, base_conf)))
            elif depth_offset > cfg.depth_margin:
                edges.append((id_src, id_tgt, "behind", _edge_confidence(depth_offset, cfg, base_conf)))
    return edges


def decode_occlusion_edges(
    occlusion_probs: Dict[str, torch.Tensor],
    object_ids: Sequence[str],
    edge_mask: torch.Tensor,
    config: Optional[SymbolicDecoderConfig] = None,
) -> List[Tuple[str, str, str, float]]:
    """OcclusionHead's occludes/occluded_by probabilities -> discrete edges.
    Self-pairs are always skipped (an object cannot occlude itself),
    regardless of the predicted probability, via `edge_mask`."""
    cfg = config or SymbolicDecoderConfig()
    occludes = occlusion_probs["occludes"]
    occluded_by = occlusion_probs["occluded_by"]
    n = occludes.shape[0]

    edges: List[Tuple[str, str, str, float]] = []
    for i in range(n):
        for j in range(n):
            if i == j or not bool(edge_mask[i, j]):
                continue
            id_src, id_tgt = object_ids[i], object_ids[j]
            p_occludes = float(occludes[i, j])
            if p_occludes >= cfg.occlusion_edge_threshold:
                edges.append((id_src, id_tgt, "occludes", p_occludes))
            p_occluded_by = float(occluded_by[i, j])
            if p_occluded_by >= cfg.occlusion_edge_threshold:
                edges.append((id_src, id_tgt, "occluded_by", p_occluded_by))
    return edges


class SymbolicDecoder:
    """Pure deterministic post-processing (no learned parameters). Converts
    one scene's OrdSpaR outputs into the exact `scene_graph.json` schema."""

    def __init__(self, config: Optional[SymbolicDecoderConfig] = None):
        self.config = config or SymbolicDecoderConfig()

    def decode(
        self,
        bundles: Sequence[ObjectFeatureBundle],
        attribute_logits: Dict[str, torch.Tensor],
        phi: torch.Tensor,
        visibility_scores: torch.Tensor,
        occlusion_probs: Dict[str, torch.Tensor],
        edge_mask: torch.Tensor,
        image_path: str = "",
        graph_image: str = "",
    ) -> dict:
        """
        Args:
            bundles: per-object raw features (for id/centroid/extent/bbox
                pass-through and the existence-confidence proxy — see
                module docstring re: the removed Existence Head).
            attribute_logits: AttributeHead output.
            phi: (N, 2) OrdinalHead output.
            visibility_scores: (N,) VisibilityHead output.
            occlusion_probs: OcclusionHead output ('overlap', 'occludes', 'occluded_by').
            edge_mask: (N, N) bool, False on the diagonal (from `build_self_edge_mask`).

        Returns:
            dict matching `SceneGraphBuilder.to_dict()`'s schema exactly.
        """
        cfg = self.config
        object_ids = [b.object_id for b in bundles]
        n = len(bundles)

        attrs_per_node = decode_attributes(attribute_logits)
        vis_per_node = decode_visibility(visibility_scores, cfg)

        node_dicts: Dict[str, dict] = {}
        for i, bundle in enumerate(bundles):
            a = attrs_per_node[i]
            v = vis_per_node[i]
            node_dicts[bundle.object_id] = {
                "id": bundle.object_id,
                "label": _rebuild_label(a["size"], a["color"], a["shape"]),
                "color": a["color"],
                "shape": a["shape"],
                "material": a["material"],
                "centroid": list(bundle.centroid),
                "extent": list(bundle.extent),
                "visibility": v["visibility"],
                "visibility_score": v["visibility_score"],
                "fully_visible": v["fully_visible"],
                "partially_visible": v["partially_visible"],
                "heavily_occluded": v["heavily_occluded"],
                "uncertain": v["uncertain"],
                "bbox": list(bundle.bbox),
                "scale_is_metric": False,
                "size": a["size"],
                "is_unique_referent": False,
                "min_referring_expression": {},
                "on_ground": False,
                "mask_reliable": True,
                "shape_source": "ordspar",
                "shape_reliable": True,
                "confidence": {
                    "existence": bundle.detection_confidence,
                    "color": a["color_confidence"],
                    "shape": a["shape_confidence"],
                    "material": a["material_confidence"],
                    "size": a["size_confidence"],
                    "geometry": bundle.detection_confidence,
                },
            }

        all_nodes = list(node_dicts.values())
        for nd in all_nodes:
            min_expr, is_unique = _minimal_referring_expression(nd, all_nodes)
            nd["min_referring_expression"] = min_expr
            nd["is_unique_referent"] = is_unique

        directional_edges = decode_directional_relations(phi, object_ids, node_dicts, cfg)
        occlusion_edges = decode_occlusion_edges(occlusion_probs, object_ids, edge_mask, cfg)

        id_to_idx = {oid: idx for idx, oid in enumerate(object_ids)}
        overlap = occlusion_probs["overlap"]

        edges: List[dict] = []
        for id_src, id_tgt, relation, conf in directional_edges + occlusion_edges:
            feats = _compute_edge_features(node_dicts[id_src], node_dicts[id_tgt])
            feats["occlusion_score"] = round(float(overlap[id_to_idx[id_src], id_to_idx[id_tgt]]), 4)
            edges.append(self._make_edge(id_src, id_tgt, relation, conf, feats))

        return {
            "image_path": image_path,
            "nodes": all_nodes,
            "edges": edges,
            "num_nodes": n,
            "num_edges": len(edges),
            "graph_image": graph_image,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

    @staticmethod
    def _make_edge(src: str, tgt: str, relation: str, confidence: float, features: dict) -> dict:
        return {
            "source": src,
            "target": tgt,
            "relation": relation,
            "confidence": round(float(confidence), 4),
            "relation_confidence": round(float(confidence), 4),
            "features": {
                "distance": features.get("distance", 0.0),
                "depth_difference": features.get("depth_difference", 0.0),
                "depth_gap": features.get("depth_gap", 0.0),
                "overlap_ratio": features.get("overlap_ratio", 0.0),
                "occlusion_score": features.get("occlusion_score", 0.0),
                "relative_angle": features.get("relative_angle", 0.0),
            },
        }
