"""
test_visualization.py — Lifted 3D Scene Graph Gate Test (Matplotlib, no Open3D)
================================================================================
Visualization-only gate test. Reads EXISTING pipeline outputs and renders a
lifted 3D scene graph (segmented objects + lifted nodes + relation edges +
labels). Does not run or modify any pipeline stage.

Gate criteria:
    ✓  scene_graph_3d.png written (primary hero view)
    ✓  scene_graph_3d_front/back/left/right/top/isometric.png written

Usage (defaults match the test_stage_* outputs):
    conda activate final_full_pipeline
    cd FINAL_FULL_PIPELINE
    python experiments/gates/test_visualization.py --image data/test.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_RENDERS = (
    "scene_graph_3d.png",
    "scene_graph_3d_front.png",
    "scene_graph_3d_back.png",
    "scene_graph_3d_left.png",
    "scene_graph_3d_right.png",
    "scene_graph_3d_top.png",
    "scene_graph_3d_isometric.png",
)


def run_test(
    image_path: Path,
    masks_json: Path,
    scene_graph_json: Path,
    output_dir: Path,
) -> bool:
    from graphspar3d.visualization.scene_graph_3d import SceneGraph3DVisualizer

    print(f"\n{'='*60}")
    print("  Visualization Gate Test — Lifted 3D Scene Graph")
    print(f"  Image            : {image_path}")
    print(f"  masks.json       : {masks_json}")
    print(f"  scene_graph.json : {scene_graph_json}")
    print(f"  output_dir       : {output_dir}")
    print(f"{'='*60}\n")

    viz = SceneGraph3DVisualizer()
    viz.run(
        image_path=image_path,
        masks_json=masks_json,
        scene_graph_json=scene_graph_json,
        output_dir=output_dir,
    )

    for fname in REQUIRED_RENDERS:
        fpath = output_dir / fname
        assert fpath.exists(), f"FAIL: render not written: {fpath}"
        assert fpath.stat().st_size > 0, f"FAIL: empty render: {fpath}"

    for fname in REQUIRED_RENDERS:
        print(f"  render       : {output_dir / fname}")
    print()
    print("  \u2713  Visualization PASSED")
    return True


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    p = argparse.ArgumentParser(description="Lifted 3D scene graph gate test")
    p.add_argument("--image", default=str(PROJECT_ROOT / "data" / "test.png"))
    p.add_argument("--masks_json",
                   default=str(PROJECT_ROOT / "outputs" / "test_stage02" / "stage02" / "masks.json"))
    p.add_argument("--scene_graph_json",
                   default=str(PROJECT_ROOT / "outputs" / "test_stage05" / "scene_graph.json"))
    p.add_argument("--output_dir",
                   default=str(PROJECT_ROOT / "outputs" / "test_visualization"))
    args = p.parse_args()

    ok = run_test(
        Path(args.image),
        Path(args.masks_json),
        Path(args.scene_graph_json),
        Path(args.output_dir),
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
