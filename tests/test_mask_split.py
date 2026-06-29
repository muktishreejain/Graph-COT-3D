"""Unit tests for SAM mask multi-object splitting."""

from __future__ import annotations

import bootstrap  # noqa: F401

import numpy as np

from models.sam2_amg import (
    _color_cluster_split_mask,
    _connected_component_splits,
    _mask_may_contain_multiple,
    _split_single_mask,
    _MaskRecord,
)


def _rec(mask: np.ndarray) -> _MaskRecord:
    area = int(mask.sum())
    ys, xs = np.where(mask)
    bbox = [float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]
    return _MaskRecord(mask, bbox, area, 0.95, 0.95)


def test_connected_components_split_two_blobs():
    mask = np.zeros((80, 80), dtype=bool)
    mask[10:30, 10:30] = True
    mask[50:70, 50:70] = True
    parts = _connected_component_splits(mask, min_area=50)
    assert len(parts) == 2


def test_color_cluster_splits_cyan_and_gray_regions():
    img = np.full((100, 120, 3), 128, dtype=np.uint8)
    mask = np.zeros((100, 120), dtype=bool)
    mask[20:55, 15:60] = True
    mask[20:55, 65:105] = True
    img[mask] = [0, 0, 0]
    img[20:55, 15:60] = [0, 220, 220]   # cyan
    img[20:55, 65:105] = [150, 150, 155]  # gray

    parts = _color_cluster_split_mask(
        mask, img, min_area=80, min_frac=0.10, delta_e_min=10.0,
    )
    assert parts is not None
    assert len(parts) == 2


def test_split_single_mask_color_path():
    img = np.full((100, 120, 3), 128, dtype=np.uint8)
    mask = np.zeros((100, 120), dtype=bool)
    mask[20:55, 15:105] = True
    img[20:55, 15:60] = [0, 220, 220]
    img[20:55, 65:105] = [150, 150, 155]

    rec = _rec(mask)
    assert _mask_may_contain_multiple(mask, img)
    parts = _split_single_mask(
        rec, img, min_pixels=80, min_frac=0.10, color_delta_e=10.0,
        enable_cc=True, enable_color=True,
    )
    assert len(parts) == 2


def test_preserves_single_object_mask():
    img = np.full((60, 60, 3), 40, dtype=np.uint8)
    yy, xx = np.ogrid[:60, :60]
    mask = ((xx - 30) ** 2 + (yy - 30) ** 2) <= 18 ** 2
    img[mask] = [200, 40, 40]

    rec = _rec(mask)
    parts = _split_single_mask(
        rec, img, min_pixels=40, min_frac=0.10, color_delta_e=14.0,
        enable_cc=True, enable_color=True,
    )
    assert len(parts) == 1
