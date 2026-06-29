"""Tests for graph-aware deduplication."""

from __future__ import annotations

import bootstrap  # noqa: F401

import numpy as np

from perception.dedup import GraphAwareDedupConfig, graph_aware_deduplicate_objects


def _disk_mask(h: int, w: int, cy: int, cx: int, r: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2)


def test_merges_same_attribute_overlapping_masks():
    h, w = 100, 100
    mask_a = _disk_mask(h, w, 50, 50, 20)
    mask_b = _disk_mask(h, w, 52, 52, 18)

    objects_3d = {
        "obj_00": {"id": "obj_00", "centroid": [0.0, 0.0, 0.5], "geometry_reliability": 0.9, "depth_std": 0.02},
        "obj_01": {"id": "obj_01", "centroid": [0.01, 0.01, 0.52], "geometry_reliability": 0.7, "depth_std": 0.04},
    }
    attributes = [
        {"id": "obj_00", "color": "gray", "color_prediction": "gray", "shape": "cube", "classifier_shape": "cube",
         "confidence": {"overall": 0.9}},
        {"id": "obj_01", "color": "gray", "color_prediction": "gray", "shape": "cube", "classifier_shape": "cube",
         "confidence": {"overall": 0.7}},
    ]
    masks_by_id = {
        "obj_00": {"id": "obj_00", "mask_area": int(mask_a.sum()), "sam_score": 0.95},
        "obj_01": {"id": "obj_01", "mask_area": int(mask_b.sum()), "sam_score": 0.80},
    }
    object_masks = {"obj_00": mask_a, "obj_01": mask_b}

    objs, attrs, report = graph_aware_deduplicate_objects(
        objects_3d, attributes, masks_by_id, object_masks,
        cfg=GraphAwareDedupConfig(iou_threshold=0.4, centroid_distance=0.15, depth_distance=0.1),
    )
    assert report["duplicates_removed"] == 1
    assert len(objs) == 1
    assert report["nodes_before_dedup"] == 2
    assert report["nodes_after_dedup"] == 1
    assert "obj_00" in objs


def test_does_not_merge_different_colors():
    h, w = 80, 80
    mask_a = _disk_mask(h, w, 40, 40, 15)
    mask_b = _disk_mask(h, w, 42, 42, 14)
    objects_3d = {
        "obj_00": {"id": "obj_00", "centroid": [0, 0, 0.5], "geometry_reliability": 0.9, "depth_std": 0.02},
        "obj_01": {"id": "obj_01", "centroid": [0.01, 0.01, 0.51], "geometry_reliability": 0.9, "depth_std": 0.02},
    }
    attributes = [
        {"id": "obj_00", "color": "gray", "shape": "cube", "confidence": {"overall": 0.9}},
        {"id": "obj_01", "color": "yellow", "shape": "cube", "confidence": {"overall": 0.9}},
    ]
    masks_by_id = {
        "obj_00": {"id": "obj_00", "mask_area": int(mask_a.sum())},
        "obj_01": {"id": "obj_01", "mask_area": int(mask_b.sum())},
    }
    _, _, report = graph_aware_deduplicate_objects(
        objects_3d, attributes, masks_by_id, {"obj_00": mask_a, "obj_01": mask_b},
    )
    assert report["duplicates_removed"] == 0


def test_containment_merge_without_high_iou():
    h, w = 120, 120
    outer = _disk_mask(h, w, 60, 60, 35)
    inner = _disk_mask(h, w, 60, 60, 15)

    objects_3d = {
        "obj_00": {"id": "obj_00", "centroid": [0, 0, 0.5], "geometry_reliability": 0.95, "depth_std": 0.01},
        "obj_01": {"id": "obj_01", "centroid": [0, 0, 0.51], "geometry_reliability": 0.6, "depth_std": 0.03},
    }
    attributes = [
        {"id": "obj_00", "color": "blue", "shape": "sphere", "confidence": {"overall": 0.9}},
        {"id": "obj_01", "color": "blue", "shape": "sphere", "confidence": {"overall": 0.6}},
    ]
    masks_by_id = {
        "obj_00": {"id": "obj_00", "mask_area": int(outer.sum()), "sam_score": 0.9},
        "obj_01": {"id": "obj_01", "mask_area": int(inner.sum()), "sam_score": 0.7},
    }
    _, _, report = graph_aware_deduplicate_objects(
        objects_3d, attributes, masks_by_id, {"obj_00": outer, "obj_01": inner},
        cfg=GraphAwareDedupConfig(iou_threshold=0.9, containment_threshold=0.85, centroid_distance=0.05, depth_distance=0.05),
    )
    assert report["duplicates_removed"] == 1
    assert report["merged_objects"][0]["kept"] == "obj_00"
