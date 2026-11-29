"""Re-run Stage 02 on an existing run (new crop_mode / classifier)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.psg3d.uncertainty.pipeline.stage02_attributes import Stage02Attributes
from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir, resolve_shape_classifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--crop_mode", default="scene_bbox", choices=("scene_bbox", "mask_composite"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run = args.run_dir.resolve()
    mgr = OutputManager(run)
    masks_payload = json.loads((run / "01_masks" / "masks.json").read_text(encoding="utf-8"))
    image_path = Path(masks_payload.get("image_path") or (run / "image.png"))
    if not image_path.is_file():
        attr_path = mgr.attributes_json
        if attr_path.is_file():
            image_path = Path(json.loads(attr_path.read_text(encoding="utf-8")).get("image_path", image_path))
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found for {run}")
    Stage02Attributes(
        dinov2_path=str(resolve_dinov2_dir()),
        shape_checkpoint=resolve_shape_classifier(),
        device=args.device,
        debug_dir=mgr.attributes_dir,
        crop_mode=args.crop_mode,
    ).run(out=mgr, image_path=image_path)
    print(f"Updated {mgr.attributes_json}")


if __name__ == "__main__":
    main()
