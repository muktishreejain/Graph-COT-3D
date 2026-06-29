"""Unit tests for scene-graph spatial relation semantics."""

from __future__ import annotations

import bootstrap  # noqa: F401

from graph.scene_graph_builder import (
    SceneGraphBuilder,
    SceneGraphRelationConfig,
    _dense_directional_edges_for_ordered_pair,
    _infer_lateral_size,
    _sanitize_extent,
)


def _node(oid: str, x: float, z: float, bbox=None) -> dict:
    return {
        "id": oid,
        "centroid": [x, 0.0, z],
        "bbox": bbox or [0, 0, 10, 10],
        "extent": [0.1, 0.1, 0.1],
        "confidence": {"geometry": 0.9, "existence": 0.9},
        "mask_edge_weight": 1.0,
    }


def test_right_of_when_source_is_right():
    cfg = SceneGraphRelationConfig()
    a = _node("obj_04", 0.307, 0.5)
    b = _node("obj_06", -0.214, 0.5)
    rels = _dense_directional_edges_for_ordered_pair("obj_04", "obj_06", a, b, cfg)
    assert ("obj_04", "obj_06", "right_of") in {(s, t, r) for s, t, r, _ in rels}


def test_front_of_when_source_is_closer():
    cfg = SceneGraphRelationConfig()
    a = _node("obj_00", 0.0, 0.543)
    b = _node("obj_01", 0.0, 0.864)
    rels = _dense_directional_edges_for_ordered_pair("obj_00", "obj_01", a, b, cfg)
    assert ("obj_00", "obj_01", "front_of") in {(s, t, r) for s, t, r, _ in rels}


def test_dense_pair_emits_inverse_on_reverse_order():
    cfg = SceneGraphRelationConfig()
    a = _node("a", 0.0, 0.5)
    b = _node("b", 0.1, 0.4)
    fwd = {(s, t, r) for s, t, r, _ in _dense_directional_edges_for_ordered_pair("a", "b", a, b, cfg)}
    rev = {(s, t, r) for s, t, r, _ in _dense_directional_edges_for_ordered_pair("b", "a", b, a, cfg)}
    assert ("a", "b", "left_of") in fwd
    assert ("b", "a", "right_of") in rev


def test_extent_clip_and_small_size():
    cfg = SceneGraphRelationConfig(extent_z_lateral_ratio_max=1.5)
    extent = _sanitize_extent([0.046, 0.076, 0.126], "obj_08", cfg)
    assert extent[2] <= max(extent[0], extent[1]) * 1.5
    size = _infer_lateral_size(
        extent,
        [10, 10, 36, 56],
        400,
        [12000, 8000, 5000],
        [0.12, 0.15, 0.14],
        cfg,
    )
    assert size == "small"


def test_antisymmetry_passes_on_built_graph():
    builder = SceneGraphBuilder(consistency_regularizer=True)
    objects = {
        "obj_00": {
            "label": "large red cube", "centroid": [0.0, 0.0, 0.543],
            "extent": [0.1, 0.1, 0.1], "bbox": [0, 0, 50, 50], "num_points": 500,
        },
        "obj_01": {
            "label": "large blue cube", "centroid": [0.2, 0.0, 0.864],
            "extent": [0.1, 0.1, 0.1], "bbox": [60, 0, 110, 50], "num_points": 500,
        },
    }
    attrs = {
        "obj_00": {"object_name": "large red cube", "color": "red", "shape": "cube", "material": "metal"},
        "obj_01": {"object_name": "large blue cube", "color": "blue", "shape": "cube", "material": "metal"},
    }
    G = builder.build(objects, object_attributes=attrs)
    assert builder.consistency_report.get("antisymmetry_violations", 0) == 0
    assert G.number_of_edges() >= 4
