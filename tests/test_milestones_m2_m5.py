"""Tests for milestones 2-5 modules."""

from __future__ import annotations

import numpy as np

from graphspar3d.psg3d.graph.node_identity import harmonize_scene_graph, renumber_nodes_by_position
from graphspar3d.musep.perception.phantom_filter import PhantomFilterConfig, is_harmful_phantom, reject_harmful_phantoms
from graphspar3d.musep.perception.shape_cylinder_guard import apply_cylinder_confusion_guard


def test_phantom_filter_rejects_small_low_compact_crowded():
    cfg = PhantomFilterConfig(
        max_area_frac=0.025, max_compactness=0.68, max_bbox_coverage=0.035, max_sam_score=0.92,
    )
    feat = {"area_frac": 0.01, "compactness": 0.55, "bbox_coverage": 0.02, "sam_score": 0.88, "geometry_reliability": 0.85}
    ok, reason = is_harmful_phantom(feat, neighbor_count=0, cfg=cfg)
    assert ok and reason == "small_low_compact_tight_bbox_low_sam"


def test_phantom_filter_keeps_large_compact():
    cfg = PhantomFilterConfig()
    feat = {"area_frac": 0.05, "compactness": 0.85, "bbox_coverage": 0.10, "sam_score": 0.95, "geometry_reliability": 0.95}
    ok, _ = is_harmful_phantom(feat, neighbor_count=0, cfg=cfg)
    assert not ok


def test_phantom_filter_integration():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:14, 10:14] = True
    mask[10:12, 14:16] = True
    masks_by_id = {
        "obj_00": {"id": "obj_00", "bbox": [10, 10, 16, 16], "sam_score": 0.88},
        "obj_05": {"id": "obj_05", "bbox": [60, 60, 90, 90], "sam_score": 0.95},
    }
    object_masks = {
        "obj_00": mask.copy(),
        "obj_05": np.zeros((100, 100), dtype=bool),
    }
    object_masks["obj_05"][60:90, 60:90] = True
    objects_3d = {
        "obj_00": {"id": "obj_00", "bbox": masks_by_id["obj_00"]["bbox"], "geometry_reliability": 0.85},
        "obj_05": {"id": "obj_05", "bbox": masks_by_id["obj_05"]["bbox"], "geometry_reliability": 0.95},
    }
    attrs = [{"id": k} for k in masks_by_id]
    out_objs, out_attrs, rep = reject_harmful_phantoms(
        objects_3d, attrs, masks_by_id, object_masks, image_size=(100, 100),
    )
    assert rep["removed_count"] >= 1
    assert "obj_00" in rep["removed_ids"]
    assert "obj_05" not in rep["removed_ids"]
    assert len(out_objs) < len(objects_3d)


def test_cylinder_guard_cube_from_rectangular():
    shape, conf, src, probs, trace = apply_cylinder_confusion_guard(
        "cylinder", 0.7, "geometry_override", {"cube": 0.2, "sphere": 0.1, "cylinder": 0.7},
        extent=[0.1, 0.1, 0.08],
        mask_evidence={"rectangularity": 0.88, "circularity": 0.5, "box_aspect": 0.8, "top_face": "square"},
        classifier_shape="cylinder",
        classifier_margin=0.15,
    )
    assert shape == "cube"
    assert trace["guard_applied"]


def test_cylinder_guard_skips_strong_classifier():
    shape, _, _, _, trace = apply_cylinder_confusion_guard(
        "cylinder", 0.9, "classifier_strong", {"cube": 0.05, "sphere": 0.05, "cylinder": 0.9},
        extent=[0.1, 0.1, 0.08],
        mask_evidence={"rectangularity": 0.88, "circularity": 0.5, "box_aspect": 0.8},
        classifier_shape="cylinder",
        classifier_margin=0.85,
    )
    assert shape == "cylinder"
    assert not trace["guard_applied"]
    assert trace.get("guard_skipped") in ("fusion_strong", "classifier_margin_high")


def test_node_identity_harmonize_and_renumber():
    graph = {
        "nodes": [
            {"id": "obj_05", "label": "wrong", "color": "red", "shape": "cube", "size": "large",
             "bbox": [10, 10, 30, 30]},
            {"id": "obj_01", "label": "x", "color": "blue", "shape": "sphere", "size": "small",
             "bbox": [50, 50, 70, 70]},
        ],
        "edges": [{"source": "obj_05", "target": "obj_01", "relation": "left_of"}],
    }
    graph = harmonize_scene_graph(graph)
    assert graph["nodes"][0]["label"] == "large red cube"
    graph, id_map = renumber_nodes_by_position(graph)
    assert graph["nodes"][0]["id"] == "obj_00"
    assert graph["nodes"][1]["id"] == "obj_01"
    assert graph["edges"][0]["source"] in ("obj_00", "obj_01")


def test_node_identity_offset_after_filter_removal():
    """obj_00 removed by filter → contiguous renumber restores scene-step identity."""
    from graphspar3d.psg3d.graph.node_identity import apply_node_harmonization, expected_node_ids, needs_contiguous_renumber

    graph = {
        "nodes": [
            {"id": f"obj_{i:02d}", "label": f"large red cube", "color": "red", "shape": "cube",
             "size": "large", "bbox": [10 + i * 20, 10, 30 + i * 20, 30], "centroid": [0, 0, 0.5 + i * 0.1]}
            for i in range(1, 4)
        ],
        "edges": [],
    }
    assert needs_contiguous_renumber(graph)
    fixed = apply_node_harmonization(graph)
    assert [n["id"] for n in fixed["nodes"]] == expected_node_ids(3)


def test_remap_shape_debug_after_renumber():
    from graphspar3d.psg3d.graph.node_identity import remap_shape_debug

    shape_debug = {
        "objects": [
            {"id": "obj_00", "shape_prediction": "cube"},
            {"id": "obj_01", "shape_prediction": "sphere"},
            {"id": "obj_02", "shape_prediction": "cylinder"},
        ],
        "num_objects": 3,
    }
    id_map = {"obj_01": "obj_00", "obj_02": "obj_01"}
    remapped = remap_shape_debug(shape_debug, id_map)
    assert [o["id"] for o in remapped["objects"]] == ["obj_00", "obj_01"]
    assert remapped["objects"][0]["shape_prediction"] == "sphere"
