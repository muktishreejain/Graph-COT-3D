#!/usr/bin/env python3
"""Run perception-quality audits and write outputs/debug/*."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir, resolve_pipeline_tmp_base
from graphspar3d.benchmark.analysis.perception_audit import (
    audit_color_errors,
    audit_duplicates,
    audit_node_recall_detailed,
    audit_runtime,
    audit_size,
    build_fix_plan,
    write_color_errors_csv,
    write_runtime_bottlenecks_md,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Perception quality audits")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="full")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--debug_dir", type=Path, default=PROJECT_ROOT / "outputs" / "debug")
    parser.add_argument("--tmp_base", type=Path, default=None)
    parser.add_argument("--max_runtime_runs", type=int, default=200)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = (args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)).resolve()
    debug_dir = args.debug_dir.resolve()
    debug_dir.mkdir(parents=True, exist_ok=True)
    tmp_base = args.tmp_base or resolve_pipeline_tmp_base(cfg)

    print(f"Eval dir: {eval_dir}")
    print(f"Debug out: {debug_dir}")

    size_audit = audit_size(eval_dir, args.dataset, args.split, cfg)
    (debug_dir / "size_audit.json").write_text(json.dumps(size_audit, indent=2), encoding="utf-8")
    print(f"size_audit.json — {size_audit['matched_objects']} objects, "
          f"final size acc={size_audit['accuracy_final_size']}")

    color_audit = audit_color_errors(eval_dir, args.dataset, args.split, cfg)
    (debug_dir / "color_audit.json").write_text(
        json.dumps({k: v for k, v in color_audit.items() if k != "errors"}, indent=2),
        encoding="utf-8",
    )
    write_color_errors_csv(color_audit.get("errors", []), debug_dir / "color_errors.csv")
    print(f"color_errors.csv — {color_audit['num_errors']} errors, acc={color_audit['color_accuracy']}")

    recall_audit = audit_node_recall_detailed(eval_dir, args.dataset, args.split, cfg)
    (debug_dir / "node_recall_detailed.json").write_text(json.dumps(recall_audit, indent=2), encoding="utf-8")
    print(f"node_recall_detailed.json — {recall_audit.get('under_detected_scenes', 0)} under-detected scenes")

    dup_audit = audit_duplicates(eval_dir, args.dataset, args.split, cfg)
    (debug_dir / "duplicate_audit.json").write_text(json.dumps(dup_audit, indent=2), encoding="utf-8")
    print(f"duplicate_audit.json — {dup_audit['scenes_with_duplicate_labels']} scenes with dupes")

    runtime_audit = audit_runtime(tmp_base, max_runs=args.max_runtime_runs)
    (debug_dir / "runtime_audit.json").write_text(json.dumps(runtime_audit, indent=2), encoding="utf-8")
    write_runtime_bottlenecks_md(runtime_audit, debug_dir / "runtime_bottlenecks.md")
    print(f"runtime_bottlenecks.md — {runtime_audit['runs_analyzed']} pipeline runs analyzed")

    plan = build_fix_plan(size_audit, color_audit, recall_audit, dup_audit, runtime_audit)
    (debug_dir / "perception_fix_plan.md").write_text(plan, encoding="utf-8")
    print(f"perception_fix_plan.md written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
