#!/usr/bin/env python3
"""End-to-end CLEVR val: generate questions, Qwen gate, full eval, ceiling, report."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str], *, desc: str) -> int:
    print(f"\n{'=' * 70}\n{desc}\n{'=' * 70}")
    print(" ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if proc.returncode != 0:
        print(f"FAILED: {desc} (exit {proc.returncode})")
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Full CLEVR val evaluation pipeline")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="full")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_generate", action="store_true")
    parser.add_argument("--skip_qwen_gate", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no_qwen", action="store_true", help="Disable Qwen in eval (default for full 15k)")
    parser.add_argument(
        "--all_images",
        action="store_true",
        help="Generate spatial+occlusion questions for every val scene (no 60-scene filter)",
    )
    args = parser.parse_args()

    py = sys.executable
    cfg_flag = ["--config", str(args.config)] if args.config else []
    rc = 0

    if not args.skip_generate:
        gen_cmd = [
            py, "tools/benchmark/generate_spatial_questions.py", *cfg_flag,
            "--dataset", args.dataset, "--split", args.split,
        ]
        if args.all_images:
            gen_cmd.append("--all_images")
        rc = _run(
            gen_cmd,
            desc="Step 1: Generate spatial + occlusion questions from CLEVR scenes",
        )
        if rc != 0:
            return rc

    if not args.skip_qwen_gate:
        gate_cmd = [
            py, "experiments/analysis/qwen_gate.py", *cfg_flag,
            "--dataset", args.dataset, "--split", args.split,
            "--device", args.device, "--num_images", "2",
        ]
        if args.no_qwen:
            gate_cmd.append("--no_qwen")
        rc = _run(gate_cmd, desc="Step 2: Qwen gate (2 sample images)")
        if rc != 0:
            return rc

    if not args.skip_eval:
        eval_cmd = [
            py, "tools/eval/evaluate_clevr_questions.py",
            *cfg_flag,
            "--dataset", args.dataset,
            "--split", args.split,
            "--run_tag", args.run_tag,
            "--device", args.device,
        ]
        if args.force:
            eval_cmd.append("--force")
        elif args.resume:
            eval_cmd.append("--resume")
        eval_cmd.extend(["--workers", "1"])
        if args.no_qwen or args.all_images:
            eval_cmd.append("--no_qwen")
        elif not args.no_qwen:
            eval_cmd.append("--use_qwen")
        rc = _run(eval_cmd, desc="Step 3: Full validation eval (perception + spatial/occlusion Q&A)")
        if rc != 0:
            return rc

        rc = _run(
            [py, "-m", "graphspar3d.benchmark.spatial_ceiling", *cfg_flag,
             "--dataset", args.dataset, "--split", args.split,
             "--run_tag", args.run_tag],
            desc="Step 4: GT scene-graph ceiling score",
        )
        if rc != 0:
            return rc

        rc = _run(
            [py, "tools/eval/generate_final_evaluation.py", *cfg_flag,
             "--dataset", args.dataset, "--split", args.split,
             "--run_tag", args.run_tag],
            desc="Step 5: Final evaluation report",
        )

    print("\nDone.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
