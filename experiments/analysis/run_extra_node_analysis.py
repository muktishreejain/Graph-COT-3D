#!/usr/bin/env python3
"""Analyze and classify extra (unmatched) predicted nodes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.extra_node_analysis import analyze_extra_nodes
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path


def _write_report_md(report: dict, path: Path) -> None:
    lines = [
        "# Extra Node Analysis",
        "",
        f"**Total extra nodes analyzed:** {report['total_extra_nodes_analyzed']}",
        "",
        report.get("interpretation", {}).get("summary", ""),
        "",
        "## Category Breakdown",
        "",
        "| Category | Count | % | Avg Mask Area | Avg Confidence | Avg Depth Z | Avg Depth Std |",
        "|----------|------:|--:|--------------:|---------------:|------------:|--------------:|",
    ]
    for cat, s in report.get("category_stats", {}).items():
        if s["count"] == 0:
            continue
        lines.append(
            f"| {cat} | {s['count']} | {s['percentage']}% | {s['avg_mask_area']} | "
            f"{s['avg_confidence']} | {s['avg_depth_z']} | {s['avg_depth_std']} |"
        )
    lines.extend([
        "",
        "## What extra nodes actually are",
        "",
    ])
    for item in report.get("interpretation", {}).get("primary_causes", []):
        lines.append(
            f"- **{item['category']}** ({item['percentage']}%): "
            f"avg area {item['avg_mask_area']} px"
        )
    lines.extend([
        "",
        f"Visual examples: `{report.get('visualization_dir')}` ({report.get('visualization_count')} images)",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify extra predicted nodes")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--eval_dir", type=Path, default=PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs" / "extra_node_analysis")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--max_examples", type=int, default=100)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split)
    _, _, scenes_path = resolve_paths(args.dataset, args.split, cfg)
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}

    out_dir = args.output_dir.resolve()
    report = analyze_extra_nodes(
        args.eval_dir.resolve(),
        scenes_by_index,
        sorted(by_image.keys()),
        out_dir,
        max_examples=args.max_examples,
        limit=args.limit,
    )

    out_json = out_dir / "extra_node_analysis.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_report_md(report, out_dir / "extra_node_analysis.md")
    print(json.dumps({
        "total": report["total_extra_nodes_analyzed"],
        "category_counts": report["category_counts"],
        "interpretation": report["interpretation"]["summary"],
        "report": str(out_json),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
