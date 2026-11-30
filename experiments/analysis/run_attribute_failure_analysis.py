#!/usr/bin/env python3
"""Analyze C_attribute_filter failures with counterfactual oracles."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.analysis.attribute_failure_analysis import analyze_attribute_filter_failures, write_attribute_failure_report_md
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Attribute filter failure deep analysis")
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="full")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = (args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)).resolve()
    out_dir = (args.out_dir or eval_dir / "attribute_failure_analysis").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    failure_path = eval_dir / "failure_analysis" / "failure_analysis.json"
    if not failure_path.is_file():
        print(f"Missing {failure_path}", file=sys.stderr)
        return 1

    failures = json.loads(failure_path.read_text(encoding="utf-8")).get("failed_questions", [])
    spatial_path = resolve_spatial_questions_path(cfg)
    questions, _, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split)
    questions_by_qid = {q["qid"]: q for q in questions if q.get("qid")}

    _, _, scenes_path = resolve_paths(args.dataset, args.split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    print(f"Analyzing attribute-filter failures from {eval_dir} ...")
    report = analyze_attribute_filter_failures(eval_dir, failures, questions_by_qid, scenes_by_index)

    (out_dir / "attribute_failure_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_attribute_failure_report_md(report, out_dir / "attribute_failure_report.md")

    rows = report["top_100_examples"]
    if rows:
        fields = [
            "qid", "image_filename", "category", "question", "ground_truth", "prediction",
            "fixed_by_perfect_color_matched", "fixed_by_perfect_color_neutralize", "color_confusion",
        ]
        with (out_dir / "top_100_examples.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for row in rows:
                r = dict(row)
                if r.get("color_confusion"):
                    r["color_confusion"] = f"{r['color_confusion'][0]}->{r['color_confusion'][1]}"
                w.writerow({k: r.get(k) for k in fields})

    cf = report["counterfactual"]["perfect_color_matched_only"]
    print(f"\nTotal: {report['total_failures']}")
    print("Categories:", report["category_counts"])
    print(f"Perfect color fixes: {cf['fixed']} ({cf['pct_of_attr_failures']}% of attr failures)")
    print(f"Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
