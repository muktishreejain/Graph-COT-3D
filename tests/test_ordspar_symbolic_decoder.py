"""Unit + integration tests for ordspar.symbolic_decoder — Stage 6 of the
OrdSpaR integration. The integration test at the bottom feeds a decoded
graph directly into `core.scene_graph_io` (the symbolic executor's schema
layer) to prove it runs unmodified against OrdSpaR output."""

from __future__ import annotations

import torch

from core.scene_graph_io import (
    build_adjacency,
    build_node_index,
    get_neighbors,
    node_matches_filters,
    query_relation_neighbors,
)
from models.color_classifier import CLEVR_COLORS
from models.material_classifier import CLEVR_MATERIALS
from models.shape_classifier import CLEVR_SHAPES
from ordspar.edge_encoder import build_self_edge_mask
from ordspar.heads import CLEVR_SIZES
from ordspar.node_encoder import ObjectFeatureBundle
from ordspar.symbolic_decoder import (
    SymbolicDecoder,
    SymbolicDecoderConfig,
    decode_attributes,
    decode_directional_relations,
    decode_occlusion_edges,
    decode_visibility,
)

VALID_RELATIONS = {"left_of", "right_of", "front_of", "behind", "occludes", "occluded_by"}
REQUIRED_NODE_KEYS = {
    "id", "label", "color", "shape", "material", "centroid", "extent",
    "visibility", "visibility_score", "fully_visible", "partially_visible",
    "heavily_occluded", "uncertain", "bbox", "scale_is_metric", "size",
    "is_unique_referent", "min_referring_expression", "on_ground",
    "mask_reliable", "shape_source", "shape_reliable", "confidence",
}
REQUIRED_EDGE_KEYS = {"source", "target", "relation", "confidence", "relation_confidence", "features"}
REQUIRED_EDGE_FEATURE_KEYS = {"distance", "depth_difference", "depth_gap", "overlap_ratio", "occlusion_score", "relative_angle"}


def _one_hot_logits(num_nodes: int, num_classes: int, chosen_idx: int, magnitude: float = 10.0) -> torch.Tensor:
    logits = torch.zeros(num_nodes, num_classes)
    logits[:, chosen_idx] = magnitude
    return logits


def _make_bundle(obj_id, centroid, extent, bbox) -> ObjectFeatureBundle:
    return ObjectFeatureBundle(
        object_id=obj_id,
        dino_feature=torch.zeros(768).numpy(),
        centroid=centroid,
        extent=extent,
        bbox=bbox,
        mask_area=1000.0,
        depth_std=0.01,
        visibility_ratio=1.0,
        detection_confidence=0.9,
    )


# ── decode_attributes ────────────────────────────────────────────────────────


def test_decode_attributes_picks_argmax():
    shape_idx, color_idx, material_idx, size_idx = 1, 3, 0, 1
    logits = {
        "shape": _one_hot_logits(2, len(CLEVR_SHAPES), shape_idx),
        "color": _one_hot_logits(2, len(CLEVR_COLORS), color_idx),
        "material": _one_hot_logits(2, len(CLEVR_MATERIALS), material_idx),
        "size": _one_hot_logits(2, len(CLEVR_SIZES), size_idx),
    }
    out = decode_attributes(logits)
    assert len(out) == 2
    assert out[0]["shape"] == CLEVR_SHAPES[shape_idx]
    assert out[0]["color"] == CLEVR_COLORS[color_idx]
    assert out[0]["material"] == CLEVR_MATERIALS[material_idx]
    assert out[0]["size"] == CLEVR_SIZES[size_idx]
    assert out[0]["shape_confidence"] > 0.99  # near-one-hot logits -> near-certain softmax


# ── decode_visibility ─────────────────────────────────────────────────────────


def test_decode_visibility_thresholds():
    scores = torch.tensor([0.95, 0.6, 0.2, 0.35, 0.92])
    out = decode_visibility(scores)
    assert out[0]["fully_visible"] and not out[0]["partially_visible"] and not out[0]["heavily_occluded"]
    assert out[1]["partially_visible"] and not out[1]["fully_visible"] and not out[1]["heavily_occluded"]
    assert out[2]["heavily_occluded"] and out[2]["uncertain"]
    assert out[3]["heavily_occluded"]  # boundary: <= 0.35
    assert out[4]["fully_visible"]  # boundary: >= 0.92


# ── decode_directional_relations ────────────────────────────────────────────


def test_decode_directional_relations_matches_heuristic_convention():
    """A left of B (phi_lat_A < phi_lat_B) and A in front of B (phi_depth_A < phi_depth_B)."""
    object_ids = ["A", "B"]
    phi = torch.tensor([[0.0, 0.0], [1.0, 1.0]])  # A: lat=0,depth=0 ; B: lat=1,depth=1
    node_dicts = {
        oid: {"confidence": {"geometry": 0.8, "existence": 0.9}} for oid in object_ids
    }
    edges = decode_directional_relations(phi, object_ids, node_dicts)
    relations = {(s, t, r) for s, t, r, c in edges}
    assert ("A", "B", "left_of") in relations
    assert ("B", "A", "right_of") in relations
    assert ("A", "B", "front_of") in relations
    assert ("B", "A", "behind") in relations
    # no contradictory relation for the same ordered pair
    assert ("A", "B", "right_of") not in relations
    assert ("A", "B", "behind") not in relations


def test_decode_directional_relations_within_margin_emits_nothing():
    object_ids = ["A", "B"]
    phi = torch.tensor([[0.0, 0.0], [1e-6, 1e-6]])  # tie within default margin
    node_dicts = {oid: {"confidence": {}} for oid in object_ids}
    cfg = SymbolicDecoderConfig(lateral_margin=1e-3, depth_margin=1e-3)
    edges = decode_directional_relations(phi, object_ids, node_dicts, cfg)
    assert edges == []


def test_decode_directional_relations_all_pairs_never_dropped():
    """3 well-separated objects -> every ordered pair gets exactly one lateral
    and one depth relation (6 ordered pairs * 2 = 12 edges)."""
    object_ids = ["A", "B", "C"]
    phi = torch.tensor([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]])
    node_dicts = {oid: {"confidence": {}} for oid in object_ids}
    edges = decode_directional_relations(phi, object_ids, node_dicts)
    assert len(edges) == 12


# ── decode_occlusion_edges ───────────────────────────────────────────────────


def test_decode_occlusion_edges_threshold_and_self_mask():
    object_ids = ["A", "B"]
    occludes = torch.tensor([[0.9, 0.9], [0.1, 0.9]])  # diagonal would pass threshold if not masked
    occluded_by = torch.tensor([[0.9, 0.1], [0.9, 0.9]])
    overlap = torch.zeros(2, 2)
    probs = {"occludes": occludes, "occluded_by": occluded_by, "overlap": overlap}
    edge_mask = build_self_edge_mask(2)
    edges = decode_occlusion_edges(probs, object_ids, edge_mask)
    relations = {(s, t, r) for s, t, r, c in edges}
    assert ("A", "B", "occludes") in relations
    assert ("B", "A", "occluded_by") in relations
    # self-pairs never emitted even though occludes[0,0]/occludes[1,1] >= threshold
    assert not any(s == t for s, t, r, c in edges)


# ── SymbolicDecoder end-to-end ───────────────────────────────────────────────


def _decode_two_object_scene():
    bundles = [
        _make_bundle("obj_0", [0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, 0.0, 50.0, 50.0]),
        _make_bundle("obj_1", [1.0, 0.0, 1.0], [0.5, 0.5, 0.5], [80.0, 80.0, 130.0, 130.0]),
    ]
    n = 2
    attribute_logits = {
        "shape": _one_hot_logits(n, len(CLEVR_SHAPES), 0),
        "color": _one_hot_logits(n, len(CLEVR_COLORS), 1),
        "material": _one_hot_logits(n, len(CLEVR_MATERIALS), 1),
        "size": _one_hot_logits(n, len(CLEVR_SIZES), 1),
    }
    phi = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    visibility_scores = torch.tensor([0.95, 0.2])
    occlusion_probs = {
        "occludes": torch.tensor([[0.0, 0.6], [0.1, 0.0]]),
        "occluded_by": torch.tensor([[0.0, 0.1], [0.6, 0.0]]),
        "overlap": torch.tensor([[0.0, 0.3], [0.3, 0.0]]),
    }
    edge_mask = build_self_edge_mask(n)

    decoder = SymbolicDecoder()
    return decoder.decode(
        bundles, attribute_logits, phi, visibility_scores, occlusion_probs, edge_mask,
        image_path="scene_0001.png",
    )


def test_symbolic_decoder_top_level_schema():
    graph = _decode_two_object_scene()
    assert set(graph.keys()) >= {"image_path", "nodes", "edges", "num_nodes", "num_edges", "graph_image", "timestamp"}
    assert graph["num_nodes"] == 2
    assert graph["num_edges"] == len(graph["edges"])
    assert graph["image_path"] == "scene_0001.png"


def test_symbolic_decoder_node_schema_complete():
    graph = _decode_two_object_scene()
    for node in graph["nodes"]:
        assert REQUIRED_NODE_KEYS <= set(node.keys())
        assert node["shape"] == CLEVR_SHAPES[0]
        assert node["color"] == CLEVR_COLORS[1]
        assert node["size"] == CLEVR_SIZES[1]
        assert isinstance(node["confidence"], dict)
        assert set(node["confidence"].keys()) == {"existence", "color", "shape", "material", "size", "geometry"}


def test_symbolic_decoder_edge_schema_and_relations_valid():
    graph = _decode_two_object_scene()
    assert len(graph["edges"]) > 0
    for edge in graph["edges"]:
        assert REQUIRED_EDGE_KEYS <= set(edge.keys())
        assert edge["relation"] in VALID_RELATIONS
        assert REQUIRED_EDGE_FEATURE_KEYS <= set(edge["features"].keys())
        assert edge["source"] != edge["target"]


def test_symbolic_decoder_visibility_and_uniqueness_wired():
    graph = _decode_two_object_scene()
    nodes_by_id = {n["id"]: n for n in graph["nodes"]}
    assert nodes_by_id["obj_0"]["fully_visible"] is True
    assert nodes_by_id["obj_1"]["heavily_occluded"] is True
    # both objects share identical decoded attributes -> neither is a unique referent by attrs alone
    assert nodes_by_id["obj_0"]["is_unique_referent"] is False


def test_symbolic_decoder_output_runs_through_existing_executor_schema_layer():
    """The real fidelity check: feed decoder output straight into
    core.scene_graph_io (unmodified) and confirm it behaves correctly —
    proving the executor needs zero changes to consume OrdSpaR's graphs."""
    graph = _decode_two_object_scene()

    node_index = build_node_index(graph)
    assert set(node_index.keys()) == {"obj_0", "obj_1"}

    adjacency = build_adjacency(graph)
    assert "obj_0" in adjacency or "obj_1" in adjacency

    filters = {"color": CLEVR_COLORS[1], "shape": CLEVR_SHAPES[0]}
    assert node_matches_filters(node_index["obj_0"], filters)

    # obj_0 is left_of / front_of obj_1 by construction (phi_lat/phi_depth: 0 < 1)
    left_neighbors = get_neighbors(graph, {"obj_0"}, "left_of", direction="outgoing")
    assert "obj_1" in left_neighbors

    # query_relation_neighbors: "what is right_of obj_0" should resolve via
    # the complementary-relation traversal table (right_of:incoming +
    # left_of:outgoing), unmodified, and correctly find obj_1.
    result, triples, mode = query_relation_neighbors(graph, {"obj_0"}, "right_of")
    assert result == {"obj_1"}
    # nothing in this 2-object scene is behind obj_1 (obj_1 is the furthest object)
    result_behind, _, _ = query_relation_neighbors(graph, {"obj_1"}, "behind")
    assert result_behind == set()
