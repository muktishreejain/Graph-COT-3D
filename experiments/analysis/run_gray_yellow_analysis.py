#!/usr/bin/env python3
"""Analyze gray→yellow color failures with multi-region measurement and visualizations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir
from graphspar3d.benchmark.analysis.gray_yellow_analysis import analyze_gray_yellow_failures, write_gray_yellow_report_md
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Gray→yellow color failure analysis")
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="full")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--max_failures", type=int, default=100)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = (args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)).resolve()
    out_dir = (args.out_dir or PROJECT_ROOT / "outputs" / "debug" / "gray_yellow_analysis").resolve()

    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split)
    image_filenames = sorted(by_image.keys())

    _, _, scenes_path = resolve_paths(args.dataset, args.split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    print(f"Analyzing gray→yellow failures from {eval_dir} ...")
    report = analyze_gray_yellow_failures(
        eval_dir, scenes_by_index, image_filenames, out_dir, max_failures=args.max_failures,
    )

    (out_dir / "gray_yellow_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_gray_yellow_report_md(report, out_dir / "gray_yellow_report.md")

    rows = report.get("records", [])
    if rows:
        with (out_dir / "gray_yellow_measurements.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "rank", "image_filename", "object_id", "pred_color", "color_confidence",
                "all_pixels", "center_only", "eroded", "top50_brightest",
                "fixed_by_eroded", "fixed_by_center", "fixed_by_interior_either",
                "boundary_yellow_frac", "interior_yellow_frac",
            ])
            w.writeheader()
            for r in rows:
                m = r["measurements"]
                bs = r["boundary_interior_stats"]
                w.writerow({
                    "rank": r["rank"],
                    "image_filename": r["image_filename"],
                    "object_id": r["object_id"],
                    "pred_color": r["pred_color"],
                    "color_confidence": r["color_confidence"],
                    "all_pixels": f"{m['all_pixels']['color']}({m['all_pixels']['confidence']:.3f})",
                    "center_only": f"{m['center_only']['color']}({m['center_only']['confidence']:.3f})",
                    "eroded": f"{m['eroded']['color']}({m['eroded']['confidence']:.3f})",
                    "top50_brightest": f"{m['top50_brightest']['color']}({m['top50_brightest']['confidence']:.3f})",
                    "fixed_by_eroded": r["fixed_by_eroded"],
                    "fixed_by_center": r["fixed_by_center"],
                    "fixed_by_interior_either": r["fixed_by_interior_either"],
                    "boundary_yellow_frac": bs["boundary"]["yellow_hue_frac"],
                    "interior_yellow_frac": bs["interior"]["yellow_hue_frac"],
                })

    ic = report["interior_combined_fix"]
    print(f"\nTotal gray→yellow: {report['total_gray_yellow_in_eval']}")
    print(f"Analyzed: {report['analyzed_top_n']}")
    print(f"Fixed by eroded mask: {report['fix_rates']['eroded']['fixed']} ({report['fix_rates']['eroded']['rate_pct']}%)")
    print(f"Fixed by center only: {report['fix_rates']['center_only']['fixed']} ({report['fix_rates']['center_only']['rate_pct']}%)")
    print(f"Fixed by interior (eroded|center): {ic['fixed']} ({ic['rate_pct']}%)")
    print(f"Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
