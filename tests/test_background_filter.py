"""Tests for background-fragment rejection."""

from __future__ import annotations

import bootstrap  # noqa: F401

import numpy as np

from perception.background_filter import BackgroundFilterConfig, is_background_fragment


def test_rejects_floor_scale_mask():
    feat = {
        "area_frac": 0.85,
        "bbox_coverage": 0.99,
        "geometry_reliability": 0.0,
        "depth_std": 0.39,
        "compactness": 0.70,
        "cy_norm": 0.50,
        "touches_bottom": True,
        "object_id": "obj_00",
    }
    reject, reason = is_background_fragment(feat, BackgroundFilterConfig())
    assert reject
    assert reason == "large_area_low_geometry"


def test_keeps_normal_object():
    feat = {
        "area_frac": 0.05,
        "bbox_coverage": 0.08,
        "geometry_reliability": 0.88,
        "depth_std": 0.02,
        "compactness": 0.72,
        "cy_norm": 0.45,
        "touches_bottom": False,
        "object_id": "obj_01",
    }
    reject, _ = is_background_fragment(feat, BackgroundFilterConfig())
    assert not reject
