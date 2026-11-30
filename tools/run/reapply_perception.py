"""Re-run perception arbitration on an existing pipeline run (no VGGT reload)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.perception.apply import apply_perception_refinement, log_before_after_table, resolve_classifier_inputs
from graphspar3d.pipeline_io.config import load_merged_config, load_perception_config

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    run_dir = args.run_dir.resolve()
    attrs = json.loads((run_dir / "02_attributes" / "attributes.json").read_text(encoding="utf-8"))
    shape_debug = json.loads((run_dir / "02_attributes" / "shape_debug.json").read_text(encoding="utf-8"))
    objects_3d = json.loads((run_dir / "03_geometry" / "objects_3d.json").read_text(encoding="utf-8"))["objects"]
    masks = json.loads((run_dir / "01_masks" / "masks.json").read_text(encoding="utf-8"))
    masks_by_id = {m["id"]: m for m in masks["masks"]}
    img_h, img_w = masks["image_size"]

    debug_by_id = {o["id"]: o for o in shape_debug["objects"]}
    pre_attrs = [
        resolve_classifier_inputs(a, shape_debug_by_id=debug_by_id, masks_by_id=masks_by_id)
        for a in attrs["objects"]
    ]

    cfg = load_merged_config(PROJECT_ROOT / "configs")
    perception_cfg = load_perception_config(cfg).__dict__
    point_map = np.load(run_dir / "03_geometry" / "point_map.npz")["point_map"]

    refined, table = apply_perception_refinement(
        pre_attrs,
        objects_3d,
        masks_by_id,
        point_map,
        (img_h, img_w),
        run_dir / "01_masks",
        perception_cfg,
    )
    log_before_after_table(table)
    attrs["objects"] = refined
    (run_dir / "02_attributes" / "attributes.json").write_text(json.dumps(attrs, indent=2), encoding="utf-8")
    logger.info("Updated %s", run_dir / "02_attributes" / "attributes.json")


if __name__ == "__main__":
    main()
