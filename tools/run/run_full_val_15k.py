#!/usr/bin/env python3
"""
Full CLEVR val (15k images): spatial+occlusion questions, perception eval, ceiling, report.

GT answers come from CLEVR scene JSON only (never from the perception pipeline).
Predicted answers come from the perception scene graph only (no Qwen).

Per-image outputs: outputs/final_full_validation_paper/full/<image_folder>/
Resume: re-run with default flags (skips images that already have predictions.json).
"""

from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(description="15k CLEVR val evaluation (spatial + occlusion)")
    parser.add_argument("--config", type=Path, default=Path("configs/clevr.yaml"))
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="full")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_generate", action="store_true", help="Reuse existing spatialquestions.json")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--skip_ceiling", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run all images (ignore resume)")
    parser.add_argument("--resume", action="store_true", help="Skip completed images (default when not --force)")
    args = parser.parse_args()

    py = sys.executable
    cfg = ["--config", str(args.config)]
    rc = 0

    if not args.skip_generate:
        rc = _run(
            [
                py, "tools/benchmark/generate_spatial_questions.py", *cfg,
                "--dataset", args.dataset, "--split", args.split,
                "--all_images",
            ],
            desc="Step 1/4: Generate spatial+occlusion questions for all 15k val scenes",
        )
        if rc != 0:
            return rc

    if not args.skip_eval:
        eval_cmd = [
            py, "tools/eval/evaluate_clevr_questions.py", *cfg,
            "--dataset", args.dataset,
            "--split", args.split,
            "--run_tag", args.run_tag,
            "--device", args.device,
            "--no_qwen",
            "--workers", "1",
        ]
        if args.force:
            eval_cmd.append("--force")
        elif args.resume:
            eval_cmd.append("--resume")
        rc = _run(
            eval_cmd,
            desc="Step 2/4: Perception + spatial/occlusion Q&A (full phase artifacts, resume)",
        )
        if rc != 0:
            return rc

    if not args.skip_ceiling:
        rc = _run(
            [
                py, "-m", "graphspar3d.benchmark.spatial_ceiling", *cfg,
                "--dataset", args.dataset, "--split", args.split,
                "--run_tag", args.run_tag,
            ],
            desc="Step 3/4: GT scene-graph ceiling score",
        )
        if rc != 0:
            return rc

        rc = _run(
            [
                py, "tools/eval/generate_final_evaluation.py", *cfg,
                "--dataset", args.dataset, "--split", args.split,
                "--run_tag", args.run_tag,
            ],
            desc="Step 4/4: Final evaluation report",
        )

    print("\n15k val pipeline finished.")
    print(f"Outputs: outputs/final_full_validation_paper/{args.run_tag}/")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
