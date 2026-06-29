"""Tests for under-detection recovery helpers."""

from __future__ import annotations

import bootstrap  # noqa: F401

import numpy as np

from models.sam2_amg import Sam2AmgDiscovery, _MaskRecord


def test_depth_gap_cc_recovery_adds_in_sparse_cell():
    amg = Sam2AmgDiscovery(
        checkpoint="dummy",
        depth_variance_pass_enabled=True,
        depth_std_grid=2,
        depth_std_thresh=0.01,
        depth_gap_coverage_max=0.5,
        small_object_area_floor=10,
        cc_min_area_frac=0.0001,
        cc_min_saturation=20,
    )
    H, W = 100, 100
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[10:40, 10:40] = [200, 50, 50]
    point_map = np.zeros((H, W, 3), dtype=np.float32)
    point_map[:, :, 2] = 0.5
    point_map[10:40, 10:40, 2] = 0.9

    kept = [
        _MaskRecord(
            np.zeros((H, W), dtype=bool),
            [60.0, 60.0, 80.0, 80.0],
            400,
            0.9,
            0.9,
        )
    ]
    kept[0].mask[60:80, 60:80] = True

    out, report = amg._depth_gap_cc_recovery(kept, img, point_map, H, W, H * W)
    assert report["gap_cells"] >= 1
    assert len(out) >= len(kept)


def test_occlusion_proxy_recovery_partial_overlap():
    amg = Sam2AmgDiscovery(
        checkpoint="dummy",
        occlusion_proxy_pass_enabled=True,
        occlusion_proxy_iou_min=0.10,
        occlusion_proxy_iou_max=0.60,
        small_object_area_floor=10,
    )
    H, W = 80, 80
    img = np.full((H, W, 3), 128, dtype=np.uint8)
    img[20:50, 20:50] = [180, 60, 60]

    big = np.zeros((H, W), dtype=bool)
    big[20:50, 20:50] = True
    small = np.zeros((H, W), dtype=bool)
    small[35:55, 35:55] = True

    kept = [_MaskRecord(big, [20, 20, 50, 50], int(big.sum()), 0.9, 0.9)]
    rejected = [_MaskRecord(small, [35, 35, 55, 55], int(small.sum()), 0.85, 0.85)]

    out, report = amg._occlusion_proxy_recovery(kept, rejected, img, H, W, H * W)
    assert report["recovered"] >= 1
    assert len(out) > len(kept)
