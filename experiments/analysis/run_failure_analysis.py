#!/usr/bin/env python3
"""Run full failure analysis on CLEVR-SpatialOcc eval outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir, resolve_eval_questions_path
from graphspar3d.benchmark.analysis.failure_analysis import analyze_eval, write_failure_report_md
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions


def main() -> int:
    parser = argparse.ArgumentParser(description="Failure analysis for CLEVR eval")
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="full")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--questions", type=Path, default=None, help="Override spatialquestions.json path")
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = (args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)).resolve()
    out_dir = (args.out_dir or eval_dir / "failure_analysis").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = eval_dir / "clevr_results.json"
    if not results_path.is_file():
        print(f"Missing {results_path}", file=sys.stderr)
        return 1
    results = json.loads(results_path.read_text(encoding="utf-8"))

    spatial_path = resolve_eval_questions_path(
        cfg, eval_dir=eval_dir, questions_override=args.questions,
    )
    questions, _, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split, cfg)
    questions_by_qid = {q["qid"]: q for q in questions if q.get("qid")}

    _, _, scenes_path = resolve_paths(args.dataset, args.split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    print(f"Analyzing {len(results)} results from {eval_dir} ...")
    report = analyze_eval(eval_dir, results, questions_by_qid, scenes_by_index)

    (out_dir / "failure_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_failure_report_md(report, out_dir / "failure_analysis_report.md")

    fails = report["failed_questions"]
    if fails:
        import csv
        fields = [
            "qid", "image_filename", "category", "question", "ground_truth", "prediction",
            "gt_graph_answer", "pred_graph_answer", "root_cause", "root_detail", "program",
        ]
        with (out_dir / "failed_questions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for row in fails:
                w.writerow({k: row.get(k) for k in fields})

    s = report["summary"]
    print(f"\nOverall: {s['overall_accuracy']:.2%}")
    print(f"GT ceiling: {s['gt_graph_ceiling']:.2%}")
    print(f"Pred graph: {s['predicted_graph_accuracy']:.2%}")
    print(f"Perception gap: {s['perception_gap']:.2%}")
    print(f"Failures: {s['total_failures']}")
    print(f"\nOutput: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
