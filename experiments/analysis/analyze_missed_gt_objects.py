#!/usr/bin/env python3
"""Analyze 114 unmatched GT objects at stage-01 and generate visual examples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.missed_gt_analysis import (
    collect_missed_gt_records,
    generate_examples,
    summarize_missed_gt,
)
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from dataclasses import asdict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500" / "missed_gt_analysis",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--num_examples", type=int, default=100)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    images_dir, _, scenes_path = resolve_paths("clevr", "val", cfg)
    _, by_image, _ = load_filtered_spatial_questions(
        resolve_spatial_questions_path(cfg), "clevr", "val",
    )
    image_filenames = sorted(by_image.keys())
    scenes = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records = collect_missed_gt_records(eval_dir, scenes, image_filenames)
    summary = summarize_missed_gt(records)

    examples_dir = out_dir / "examples"
    saved = generate_examples(
        records,
        eval_dir=eval_dir,
        clevr_images_dir=Path(images_dir),
        out_dir=examples_dir,
        limit=args.num_examples,
    )

    report = {
        "eval_dir": str(eval_dir),
        "stage": "01_masks",
        "match_dist_px": 28.0,
        "summary": summary,
        "records": [asdict(r) for r in records],
        "examples_generated": len(saved),
        "examples_dir": str(examples_dir),
    }
    (out_dir / "missed_gt_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Missed GT Object Analysis (Stage 01)",
        "",
        f"Total unmatched GT objects: **{summary['total_missed_gt']}**",
        "",
        "## Visibility (CLEVR depth relationships + mask overlap)",
        "",
        f"- Fully visible (nothing in front): **{summary['visibility']['fully_visible']['count']}** ({summary['visibility']['fully_visible']['pct']}%)",
        f"- Partially visible (occluder + some mask overlap): **{summary['visibility']['partially_visible']['count']}** ({summary['visibility']['partially_visible']['pct']}%)",
        f"- Heavily occluded (occluder, little/no mask overlap): **{summary['visibility']['heavily_occluded']['count']}** ({summary['visibility']['heavily_occluded']['pct']}%)",
        "",
        "## Other factors",
        "",
        f"- Behind another object: **{summary['behind_other_object']['count']}** ({summary['behind_other_object']['pct']}%)",
        f"- Small size: **{summary['small_objects']['count']}** ({summary['small_objects']['pct']}%)",
        f"- Near image border (<36px): **{summary['near_image_border']['count']}** ({summary['near_image_border']['pct']}%)",
        "",
        "## SAM overlap vs centroid matching",
        "",
        f"- GT center inside a SAM mask: **{summary['sam_mask_covers_gt_point']['count']}** ({summary['sam_mask_covers_gt_point']['pct']}%)",
        f"- SAM mask overlaps GT disk (IoU≥0.15): **{summary['sam_mask_overlaps_gt_disk']['count']}** ({summary['sam_mask_overlaps_gt_disk']['pct']}%)",
        f"- Overlap but centroid >28px (mismatch): **{summary['centroid_mismatch_despite_overlap']['count']}** ({summary['centroid_mismatch_despite_overlap']['pct']}%)",
        "",
        "## Failure modes",
        "",
    ]
    for mode, count in summary.get("failure_modes", {}).items():
        md.append(f"- `{mode}`: **{count}**")
    md.extend([
        "",
        f"## Visual examples",
        "",
        f"Generated **{len(saved)}** crops in `{examples_dir}`.",
        "Green cross = GT centroid; yellow dot = nearest SAM mask centroid; red tint = overlapping masks.",
    ])
    (out_dir / "missed_gt_analysis.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Examples: {examples_dir} ({len(saved)} images)")
    print(f"Report: {out_dir / 'missed_gt_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
