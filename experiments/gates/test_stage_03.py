"""
test_stage_04_vggt.py — VGGT Point Map Gate Test (Stage 4)
===========================================================
Gate criteria:
    ✓  point_map.npz written
    ✓  Array shape is (H, W, 3)
    ✓  Array dtype is float32
    ✓  At least 50% of values are finite
    ✓  vggt_meta.json written with correct shape
    ✓  point_map_vis.png written

Usage:
    conda activate final_full_pipeline
    cd FINAL_FULL_PIPELINE
    python experiments/gates/test_stage_03.py --image path/to/clevr_image.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def _run_dimensionality_regression_checks() -> None:
    """
    C-2 regression checks:
      Validate that VGGT adapter normalizes different tensor layouts to (H, W, 3).
    """
    import torch
    from graphspar3d.musep.models.vggt_adapter import VGGTAdapter

    adapter = VGGTAdapter(device="cpu")
    cases = [
        {"point_map": torch.randn(1, 1, 8, 10, 3)},          # (B, S, H, W, 3)
        {"point_map": torch.randn(1, 8, 10, 3)},             # (B, H, W, 3)
        {"point_map": torch.randn(1, 3, 8, 10)},             # (B, C, H, W)
        {"nested": {"world_points": torch.randn(1, 1, 8, 10, 3)}},  # nested key
    ]
    for idx, pred in enumerate(cases, start=1):
        pm = adapter._extract_point_map(pred)
        assert pm.shape == (8, 10, 3), (
            f"FAIL[C-2]: case {idx} normalized to {pm.shape}, expected (8, 10, 3)"
        )
        assert pm.dtype == np.float32, (
            f"FAIL[C-2]: case {idx} dtype {pm.dtype}, expected float32"
        )


def run_test(image_path: Path, device: str = "cuda") -> bool:
    from graphspar3d.psg3d.uncertainty.pipeline.stage03_vggt import Stage03VGGT

    print(f"\n{'='*60}")
    print(f"  Stage 04 Gate Test — VGGT Point Map")
    print(f"  Image  : {image_path}")
    print(f"  Device : {device}")
    print(f"{'='*60}\n")

    _run_dimensionality_regression_checks()
    print("  ✓  C-2 regression checks passed")

    output_dir = PROJECT_ROOT / "outputs" / "test_stage04_geometry"
    output_dir.mkdir(parents=True, exist_ok=True)

    stage = Stage03VGGT(device=device)
    point_map = stage.run(image_path, output_dir)

    # ── Validate .npz ─────────────────────────────────────────────────────────
    npz_path = output_dir / "point_map.npz"
    assert npz_path.exists(), f"FAIL: point_map.npz not written"

    pm_loaded = np.load(npz_path)
    assert "point_map" in pm_loaded, "FAIL: 'point_map' key missing from npz"
    pm = pm_loaded["point_map"]

    assert pm.ndim == 3,         f"FAIL: expected 3D array, got shape {pm.shape}"
    assert pm.shape[2] == 3,     f"FAIL: last dim must be 3, got {pm.shape[2]}"
    assert pm.dtype == np.float32, f"FAIL: dtype must be float32, got {pm.dtype}"

    finite_ratio = np.isfinite(pm).all(axis=2).mean()
    assert finite_ratio > 0.50, (
        f"FAIL: <50% of pixels have finite 3D coords (got {finite_ratio:.1%})"
    )

    # ── Validate meta ─────────────────────────────────────────────────────────
    meta_path = output_dir / "vggt_meta.json"
    assert meta_path.exists(), "FAIL: vggt_meta.json not written"
    with open(meta_path) as f:
        meta = json.load(f)
    assert "point_map_shape" in meta, "FAIL: 'point_map_shape' missing in meta"
    assert meta["point_map_shape"] == list(pm.shape), (
        f"FAIL: shape mismatch — meta says {meta['point_map_shape']}, array is {pm.shape}"
    )

    # ── Validate visualization ────────────────────────────────────────────────
    vis_path = output_dir / "point_map_vis.png"
    assert vis_path.exists(), "FAIL: point_map_vis.png not written"

    # ── Report ────────────────────────────────────────────────────────────────
    z_vals = pm[:, :, 2][np.isfinite(pm[:, :, 2])]
    print(f"  point_map.npz  : {npz_path}")
    print(f"  Shape          : {pm.shape}  (H, W, 3)")
    print(f"  Finite pixels  : {finite_ratio:.1%}")
    print(f"  Depth range    : [{z_vals.min():.4f}, {z_vals.max():.4f}]")
    print(f"  vis            : {vis_path}")
    print()
    print("  ✓  Stage 04 PASSED")
    return True


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    p = argparse.ArgumentParser(description="Stage 03 gate test")
    p.add_argument("--image",  required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    ok = run_test(Path(args.image), args.device)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
