#!/usr/bin/env python3
"""Run a graph-fidelity ablation from saved scene graphs without rerunning perception."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.graph_fidelity import run_graph_fidelity_ablation


def main() -> int:
    parser = argparse.ArgumentParser(description="Graph fidelity ablation over saved scene graphs")
    parser.add_argument("--eval-dir", type=Path, required=True, help="Base evaluation directory with per-image artifacts")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--questions-path", type=Path, default=None)
    parser.add_argument("--output-base", type=Path, default=PROJECT_ROOT / "outputs" / "paper" / "graph_fidelity_ablation")
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    report = run_graph_fidelity_ablation(
        args.eval_dir.resolve(),
        dataset=args.dataset,
        split=args.split,
        config=args.config,
        questions_path=args.questions_path,
        output_base=args.output_base,
        max_images=args.max_images,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
