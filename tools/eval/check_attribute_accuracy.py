#!/usr/bin/env python3
"""Compute per-attribute accuracy (Hungarian match on centroids)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.attribute_eval import compute_attribute_accuracy
from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Attribute accuracy vs GT scene JSON")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="densefix2")
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)
    report = compute_attribute_accuracy(eval_dir.resolve(), args.dataset, args.split, cfg)
    out_path = eval_dir / "attribute_eval.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "per_image"}
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
