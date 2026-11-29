#!/usr/bin/env python3
"""Summarize completed isolation profiles."""
from __future__ import annotations
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.mask_proposal_eval import compute_mask_proposal_recall
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path

from graphspar3d.benchmark.question_loader import image_folder_name

def main() -> int:
    cfg = load_clevr_config(PROJECT_ROOT / "configs/clevr_spatialocc_10k.yaml")
    _, by_image, _ = load_filtered_spatial_questions(resolve_spatial_questions_path(cfg), "clevr", "val")
    images = sorted(by_image.keys())[:50]
    scenes = {s["image_index"]: s for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]}
    b = compute_mask_proposal_recall(PROJECT_ROOT / "outputs/background_filter_eval/n500", scenes, images)
    ba = b["aggregate"]
    iso = PROJECT_ROOT / "outputs/under_detection_recovery/isolation"
    for p in sorted(d.name for d in iso.iterdir() if d.is_dir()):
        d = iso / p
        n = sum(1 for fn in images if (d / image_folder_name(fn) / "01_masks/masks.json").is_file())
        if n < 10:
            continue
        r = compute_mask_proposal_recall(d, scenes, images)
        ra = r["aggregate"]
        dm = ra["total_missed_gt"] - ba["total_missed_gt"]
        de = ra["total_extra_pred"] - ba["total_extra_pred"]
        rescued = max(-dm, 0)
        roi = rescued / max(de, 1)
        print(f"{p:20s} imgs={n:2d}  missed{dm:+3d}  extra{de:+3d}  ROI={roi:.3f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
