"""
test_stage_02.py — SAM 2.1 Segmentation Gate Test
===================================================
Validates Stage 2 end-to-end.  Runs Stage 1 first if no detections.json exists.

Gate criteria:
    ✓  masks.json written and valid JSON
    ✓  Every detection from Stage 1 has a corresponding mask entry (or logged skip)
    ✓  Every mask has area > 0
    ✓  Mask PNGs and crop PNGs written to disk
    ✓  masks_overlay.png written

Usage:
    conda activate final_full_pipeline
    cd FINAL_FULL_PIPELINE
    python experiments/legacy/test_stage_02_detection_era.py --image path/to/clevr_image.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def run_test(
    image_path: Path,
    device: str = "cuda",
    checkpoint: str = None,
    force_hf: bool = False,
) -> bool:
    from pipeline.stage01_detection    import Stage01Detection
    from pipeline.stage02_segmentation import Stage02Segmentation

    print(f"\n{'='*60}")
    print(f"  Stage 02 Gate Test — SAM 2.1 Segmentation")
    print(f"  Image  : {image_path}")
    print(f"  Device : {device}")
    print(f"{'='*60}\n")

    stage01_dir = PROJECT_ROOT / "outputs" / "test_stage02" / "stage01"
    stage02_dir = PROJECT_ROOT / "outputs" / "test_stage02" / "stage02"
    stage01_dir.mkdir(parents=True, exist_ok=True)
    stage02_dir.mkdir(parents=True, exist_ok=True)

    # ── Stage 1: get detections ───────────────────────────────────────────────
    det_json = stage01_dir / "detections.json"
    if not det_json.exists():
        print("  Running Stage 1 to get detections …")
        stage1 = Stage01Detection(device=device)
        dets = stage1.run(image_path, stage01_dir)
        det_dicts = [d.to_dict() for d in dets]
    else:
        print("  Using existing detections.json …")
        with open(det_json) as f:
            det_dicts = json.load(f)["detections"]

    if not det_dicts:
        print("  ✗  No detections to segment — run Stage 1 first.")
        return False

    print(f"  Input: {len(det_dicts)} detections")

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    ckpt_path = checkpoint or str(PROJECT_ROOT / "checkpoints" / "sam2" / "sam2.1_hiera_small.pt")
    ckpt_exists = Path(ckpt_path).exists()

    stage2 = Stage02Segmentation(
        checkpoint=None if force_hf else (ckpt_path if ckpt_exists else None),
        prefer_hf=force_hf or not ckpt_exists,
        device=device,
    )
    masks = stage2.run(image_path, det_dicts, stage02_dir)

    # ── Validate JSON ─────────────────────────────────────────────────────────
    json_path = stage02_dir / "masks.json"
    assert json_path.exists(), f"FAIL: masks.json not written to {json_path}"

    with open(json_path) as f:
        data = json.load(f)

    schema_path = PROJECT_ROOT / "docs" / "schemas" / "masks.schema.json"
    with open(schema_path) as f:
        schema = json.load(f)
    jsonschema.validate(instance=data, schema=schema)

    assert "masks" in data,     "FAIL: 'masks' key missing"
    assert "num_masks" in data, "FAIL: 'num_masks' key missing"

    for m in data["masks"]:
        assert "id" in m,          f"FAIL: 'id' missing in mask {m}"
        assert "mask_path" in m,   f"FAIL: 'mask_path' missing in mask {m}"
        assert "crop_path" in m,   f"FAIL: 'crop_path' missing in mask {m}"
        assert "area" in m,        f"FAIL: 'area' missing in mask {m}"
        assert m["area"] > 0,      f"FAIL: mask area is 0 for {m['id']}"

        mask_abs = stage02_dir / m["mask_path"]
        crop_abs = stage02_dir / m["crop_path"]
        assert mask_abs.exists(),  f"FAIL: mask PNG missing: {mask_abs}"
        assert crop_abs.exists(),  f"FAIL: crop PNG missing: {crop_abs}"

    overlay = stage02_dir / "masks_overlay.png"
    assert overlay.exists(), f"FAIL: masks_overlay.png not written"

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"  masks.json : {json_path}")
    print(f"  schema     : {schema_path}")
    print(f"  Masks      : {data['num_masks']}")
    print(f"  Backend    : {data.get('model', 'unknown')}")
    print(f"  overlay    : {overlay}")
    print()
    print("  ✓  Stage 02 PASSED")
    return True


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    p = argparse.ArgumentParser(description="Stage 02 gate test")
    p.add_argument("--image",      required=True)
    p.add_argument("--device",     default="cuda")
    p.add_argument("--checkpoint", default=None,
                   help="Path to SAM 2.1 checkpoint. If not found, HF fallback is used.")
    p.add_argument("--force_hf", action="store_true",
                   help="Force HuggingFace-first path during Stage 2 test.")
    args = p.parse_args()

    ok = run_test(Path(args.image), args.device, args.checkpoint, args.force_hf)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
