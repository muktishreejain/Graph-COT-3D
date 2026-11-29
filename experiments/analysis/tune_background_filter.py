#!/usr/bin/env python3
"""Tune background-fragment rejection thresholds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.analysis.background_filter_tuning import tune_thresholds
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--eval_dir", type=Path, default=PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs" / "background_filter_tuning")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    scenes = json.loads(resolve_paths("clevr", "val", cfg)[2].read_text(encoding="utf-8"))["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}

    report = tune_thresholds(
        args.eval_dir.resolve(),
        scenes_by_index,
        sorted(by_image.keys()),
        args.output_dir.resolve(),
    )
    print(json.dumps({
        "recommended": report["recommended_config"],
        "evaluation": report["recommended_evaluation"],
        "meeting_targets": report["meeting_targets_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
