"""Gate test — Stage 1 SAM2 automatic mask generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    import argparse
    import yaml
    from graphspar3d.utils.checkpoint_paths import resolve_sam2_checkpoint
    from graphspar3d.psg3d.uncertainty.pipeline.stage01_masks import Stage01Masks

    p = argparse.ArgumentParser()
    p.add_argument("--image", default=str(PROJECT_ROOT / "data" / "test.png"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    with open(PROJECT_ROOT / "configs" / "models.yaml") as f:
        cfg = yaml.safe_load(f) or {}

    out = PROJECT_ROOT / "outputs" / "test_stage01_masks"
    out.mkdir(parents=True, exist_ok=True)
    masks = Stage01Masks(checkpoint=str(resolve_sam2_checkpoint(cfg)), device=args.device).run(
        Path(args.image), out
    )
    assert (out / "masks.json").exists()
    assert (out / "mask_overlay.png").exists()
    data = json.load(open(out / "masks.json"))
    assert data["num_masks"] == len(masks)
    print(f"PASS: {len(masks)} masks → {out}")


if __name__ == "__main__":
    main()
