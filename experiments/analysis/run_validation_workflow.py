#!/usr/bin/env python3
"""Run validation workflow (Phases 1–5) on CLEVR-SpatialOcc eval outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.benchmark.analysis.validation_workflow import run_full_validation


def main() -> int:
    parser = argparse.ArgumentParser(description="Validation workflow for perception root-cause analysis")
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="full")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--phase1_limit", type=int, default=200)
    parser.add_argument("--viz_limit", type=int, default=100)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = (args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)).resolve()
    out_dir = (args.out_dir or PROJECT_ROOT / "outputs" / "debug" / "validation_workflow").resolve()

    failure_path = eval_dir / "failure_analysis" / "failure_analysis.json"
    if not failure_path.is_file():
        print(f"Missing {failure_path} — run experiments/analysis/run_failure_analysis.py first", file=sys.stderr)
        return 1

    failure_report = json.loads(failure_path.read_text(encoding="utf-8"))
    failures = failure_report.get("failed_questions", [])
    current_accuracy = failure_report.get("summary", {}).get("overall_accuracy", 0.8068) * 100

    spatial_path = resolve_spatial_questions_path(cfg)
    questions, by_image, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split)
    questions_by_qid = {q["qid"]: q for q in questions if q.get("qid")}
    image_filenames = sorted(by_image.keys())

    _, _, scenes_path = resolve_paths(args.dataset, args.split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    print(f"Running validation workflow on {eval_dir} ({len(failures)} failures, {len(image_filenames)} images)...")
    report = run_full_validation(
        eval_dir,
        cfg,
        failures,
        questions_by_qid,
        scenes_by_index,
        image_filenames,
        out_dir,
        phase1_limit=args.phase1_limit,
        viz_limit=args.viz_limit,
        current_accuracy=current_accuracy,
    )

    p1 = report["phase1"]
    print(f"\n=== Phase 1: Over-detection causality ===")
    print(f"Tested: {p1['total_tested']} | Fixed: {p1['fixed']} | Unchanged: {p1['unchanged']} | Worsened: {p1['worsened']}")
    print(f"Causal rate: {p1['causal_percentage']}% | Est. gain: +{p1['estimated_accuracy_gain_pct']} pp")

    p3 = report["phase3"]
    print(f"\n=== Phase 3: Color classifier ===")
    print(f"Checkpoint exists: {p3['exists']} | HSV fallback: {p3['hsv_fallback_used']} ({p3['runtime_stats']['hsv_fraction']:.1%})")

    p5 = report["phase5"]
    print(f"\n=== Phase 5: Roadmap ===")
    print(p5["fastest_path_summary"])
    print(f"Projected (top 3): {p5['projected_accuracy_top3_pct']}%")
    print(f"\nOutput: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
