#!/usr/bin/env python3
"""Calibrate size_boundary from CLEVR nominal geometry (no val labels)."""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.perception.shape_thresholds import _aabb_extent, _nominal_corners, _random_rotation


def _lateral_max(ext) -> float:
    return float(max(abs(ext[0]), abs(ext[1])))


def main() -> int:
    rng = np.random.default_rng(42)
    small, large = [], []
    for shape in ("cube", "sphere", "cylinder"):
        for size, bucket in (("small", small), ("large", large)):
            for _ in range(500):
                ext = _aabb_extent(_nominal_corners(shape, size), _random_rotation(rng))
                bucket.append(_lateral_max(ext))

    clevr_boundary = (float(np.percentile(small, 95)) + float(np.percentile(large, 5))) / 2.0
    # Map nominal CLEVR lateral units → typical VGGT lateral scale (small≈0.35, large≈0.70 in VGGT)
    vggt_scale = 0.35 / statistics.median(small)
    size_boundary = clevr_boundary * vggt_scale
    size_reference_median = statistics.median(small + large) * vggt_scale

    print("CLEVR nominal calibration (no val labels):")
    print(f"  clevr_boundary: {clevr_boundary:.4f}")
    print(f"  vggt_scale: {vggt_scale:.4f}")
    print(f"  size_boundary: {size_boundary:.4f}")
    print(f"  size_reference_median: {size_reference_median:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
