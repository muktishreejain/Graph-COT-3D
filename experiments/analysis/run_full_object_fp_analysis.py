#!/usr/bin/env python3
"""Analyze all full-object false positives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.full_object_fp_analysis import analyze_full_object_fps
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path


def _write_md(report: dict, path: Path) -> None:
    interp = report.get("interpretation", {})
    lines = [
        "# Full-Object False Positive Analysis",
        "",
        f"**Total analyzed:** {report.get('total_full_object_fps')}",
        "",
        interp.get("summary", ""),
        "",
        f"**Mask creation:** `{interp.get('mask_creation_stage')}` (100%)",
        f"**Dominant survival failure:** `{interp.get('dominant_survival_failure')}` ({interp.get('dominant_survival_failure_pct')}%)",
        "",
        "## Origin Attribution",
        "",
        "| Stage | Count | % | Avg SAM | Avg Conf |",
        "|-------|------:|--:|--------:|---------:|",
    ]
    for stage, s in report.get("origin_stats", {}).items():
        if s["count"] == 0:
            continue
        lines.append(f"| {stage} | {s['count']} | {s['percentage']}% | {s['avg_sam_score']} | {s['avg_confidence']} |")

    lines.extend(["", "## Clusters", "", "| Cluster | Count | % | Avg SAM | Avg Dist GT | Label Dup Rate |", "|---------|------:|--:|--------:|------------:|---------------:|"])
    for name, s in report.get("cluster_stats", {}).items():
        if s["count"] == 0:
            continue
        lines.append(
            f"| {name} | {s['count']} | {s['percentage']}% | {s['avg_sam_score']} | "
            f"{s['avg_dist_gt_px']} | {s['label_duplicate_rate']} |"
        )
    lines.append(f"\nVisual examples: `{report.get('visualization_dir')}` ({report.get('visualization_count')})")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--eval_dir", type=Path, default=PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs" / "full_object_fp_analysis")
    parser.add_argument("--max_examples", type=int, default=100)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    scenes = json.loads(resolve_paths("clevr", "val", cfg)[2].read_text(encoding="utf-8"))["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}

    out_dir = args.output_dir.resolve()
    report = analyze_full_object_fps(
        args.eval_dir.resolve(),
        scenes_by_index,
        sorted(by_image.keys()),
        out_dir,
        max_examples=args.max_examples,
    )
    out_json = out_dir / "full_object_fp_analysis.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_md(report, out_dir / "full_object_fp_analysis.md")
    print(json.dumps({
        "total": report["total_full_object_fps"],
        "dominant_mechanism": report["interpretation"].get("mask_creation_stage"),
        "dominant_survival_failure": report["interpretation"].get("dominant_survival_failure"),
        "origin_counts": report["origin_counts"],
        "cluster_counts": report["cluster_counts"],
        "report": str(out_json),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
