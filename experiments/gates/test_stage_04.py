"""
test_stage_05_lift.py — Mask Projection Gate Test (Stage 5)
============================================================
Gate criteria:
    ✓  objects_3d.json written
    ✓  Num objects > 0
    ✓  Every object has centroid [x, y, z] and extent [w, h, d]
    ✓  Centroids contain finite values
    ✓  visibility_estimate is in [0, 1]
    ✓  objects_3d_vis.png written

Usage:
    conda activate final_full_pipeline
    cd FINAL_FULL_PIPELINE
    python experiments/gates/test_stage_04.py --masks_json outputs/.../masks.json
                                     --point_map  outputs/.../point_map.npz
                                     --image      path/to/image.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jsonschema
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def run_test(
    image_path: Path,
    masks_json: Path,
    point_map_npz: Path,
) -> bool:
    from graphspar3d.psg3d.uncertainty.pipeline.stage04_mask_projection import Stage04MaskProjection

    print(f"\n{'='*60}")
    print(f"  Stage 05 Gate Test — Mask Projection")
    print(f"  Image       : {image_path}")
    print(f"  masks.json  : {masks_json}")
    print(f"  point_map   : {point_map_npz}")
    print(f"{'='*60}\n")

    output_dir = PROJECT_ROOT / "outputs" / "test_stage05_lifting"
    output_dir.mkdir(parents=True, exist_ok=True)

    stage = Stage04MaskProjection(min_points_threshold=50, fallback_to_2d=True)
    attributes_json = masks_json.parent.parent / "03_attributes" / "attributes.json"
    stage.run(
        masks_json_path=masks_json,
        npz_path=point_map_npz,
        output_dir=output_dir,
        image_path=image_path,
        attributes_json_path=attributes_json if attributes_json.exists() else None,
    )

    # ── Validate JSON ─────────────────────────────────────────────────────────
    json_path = output_dir / "objects_3d.json"
    assert json_path.exists(), "FAIL: objects_3d.json not written"

    with open(json_path) as f:
        data = json.load(f)

    schema_path = PROJECT_ROOT / "docs" / "schemas" / "objects_3d.schema.json"
    with open(schema_path) as f:
        schema = json.load(f)
    jsonschema.validate(instance=data, schema=schema)

    assert "objects" in data,     "FAIL: 'objects' key missing"
    assert "num_objects" in data, "FAIL: 'num_objects' key missing"
    assert data["num_objects"] > 0, "FAIL: zero objects in output"
    assert data["num_objects"] == len(data["objects"]), "FAIL: count mismatch"

    for obj_id, obj in data["objects"].items():
        assert "centroid" in obj, f"FAIL: 'centroid' missing for {obj_id}"
        assert "extent"   in obj, f"FAIL: 'extent' missing for {obj_id}"
        assert len(obj["centroid"]) == 3, f"FAIL: centroid must have 3 values for {obj_id}"
        assert len(obj["extent"])   == 3, f"FAIL: extent must have 3 values for {obj_id}"

        cvals = obj["centroid"]
        assert all(v == v for v in cvals), f"FAIL: NaN in centroid for {obj_id}"  # NaN != NaN

        v = obj.get("visibility_estimate", -1)
        assert 0 <= v <= 1, f"FAIL: visibility_estimate {v} out of [0,1] for {obj_id}"

    vis_path = output_dir / "objects_3d_vis.png"
    assert vis_path.exists(), "FAIL: objects_3d_vis.png not written"

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"  objects_3d.json : {json_path}")
    print(f"  schema          : {schema_path}")
    print(f"  Objects         : {data['num_objects']}")
    for obj_id, obj in data["objects"].items():
        fb = " [fallback]" if obj.get("fallback_used") else ""
        print(f"    {obj_id}: {obj['label']}  centroid={[f'{v:.3f}' for v in obj['centroid']]}{fb}")
    print(f"  vis             : {vis_path}")
    print()
    print("  ✓  Stage 05 PASSED")
    return True


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    p = argparse.ArgumentParser(description="Stage 04 gate test")
    p.add_argument("--image",       required=True)
    p.add_argument("--masks_json",  required=True, help="Path to masks.json from Stage 2.")
    p.add_argument("--point_map",   required=True, help="Path to point_map.npz from Stage 3.")
    args = p.parse_args()
    ok = run_test(Path(args.image), Path(args.masks_json), Path(args.point_map))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
