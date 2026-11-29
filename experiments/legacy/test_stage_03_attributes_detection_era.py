"""
test_stage_03_attributes.py — CLEVR Attribute Recognition Gate Test
====================================================================
Gate criteria:
    ✓  attributes.json written and schema-valid
    ✓  Every object has object_name = "{size} {color} {shape}"
    ✓  attribute_overlay.png written
    ✓  CLEVR vocabulary constraints satisfied

Usage:
    conda activate final_full_pipeline
    cd FINAL_FULL_PIPELINE
    python experiments/legacy/test_stage_03_attributes_detection_era.py \\
        --image data/test.png \\
        --masks_json outputs/.../02_segmentation/masks.json \\
        --stage2_dir outputs/.../02_segmentation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

CLEVR_SHAPES = {"cube", "sphere", "cylinder"}
CLEVR_COLORS = {"gray", "blue", "brown", "yellow", "red", "green", "purple", "cyan"}
CLEVR_MATERIALS = {"metal", "rubber"}
CLEVR_SIZES = {"small", "large"}


def run_test(
    image_path: Path,
    masks_json: Path,
    stage2_dir: Path,
    device: str = "cuda",
) -> bool:
    from pipeline.stage03_attributes import Stage03Attributes

    print(f"\n{'='*60}")
    print(f"  Stage 03 Gate Test — Object Attribute Recognition")
    print(f"  Image       : {image_path}")
    print(f"  masks.json  : {masks_json}")
    print(f"  stage2_dir  : {stage2_dir}")
    print(f"  Device      : {device}")
    print(f"{'='*60}\n")

    output_dir = PROJECT_ROOT / "outputs" / "test_stage03_attributes"
    output_dir.mkdir(parents=True, exist_ok=True)

    stage = Stage03Attributes(device=device)
    predictions = stage.run(
        masks_json_path=masks_json,
        stage2_output_dir=stage2_dir,
        output_dir=output_dir,
        image_path=image_path,
    )

    json_path = output_dir / "attributes.json"
    assert json_path.exists(), "FAIL: attributes.json not written"

    with open(json_path) as f:
        data = json.load(f)

    schema_path = PROJECT_ROOT / "docs" / "schemas" / "attributes.schema.json"
    with open(schema_path) as f:
        schema = json.load(f)
    jsonschema.validate(instance=data, schema=schema)

    assert data["num_objects"] == len(predictions), "FAIL: count mismatch"
    assert data["num_objects"] > 0, "FAIL: zero attributed objects"

    for obj in data["objects"]:
        assert obj["shape"] in CLEVR_SHAPES, f"FAIL: invalid shape {obj['shape']}"
        assert obj["color"] in CLEVR_COLORS, f"FAIL: invalid color {obj['color']}"
        assert obj["material"] in CLEVR_MATERIALS, f"FAIL: invalid material {obj['material']}"
        assert obj["size"] in CLEVR_SIZES, f"FAIL: invalid size {obj['size']}"
        expected_name = f"{obj['size']} {obj['color']} {obj['shape']}"
        assert obj["object_name"] == expected_name, (
            f"FAIL: object_name {obj['object_name']!r} != {expected_name!r}"
        )

    overlay_path = output_dir / "attribute_overlay.png"
    assert overlay_path.exists(), "FAIL: attribute_overlay.png not written"

    print(f"  attributes.json      : {json_path}")
    print(f"  attribute_overlay    : {overlay_path}")
    print(f"  Objects              : {data['num_objects']}")
    for obj in data["objects"]:
        print(f"    {obj['id']}: {obj['object_name']}  (conf={obj['confidence']:.2f})")
    print()
    print("  ✓  Stage 03 PASSED")
    return True


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    p = argparse.ArgumentParser(description="Stage 03 attribute gate test")
    p.add_argument("--image", required=True)
    p.add_argument("--masks_json", required=True)
    p.add_argument("--stage2_dir", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    ok = run_test(Path(args.image), Path(args.masks_json), Path(args.stage2_dir), args.device)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
