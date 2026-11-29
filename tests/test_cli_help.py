"""Smoke test: the documented command-line entry points start and print --help."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

ENTRY_POINTS = [
    "tools/run_pipeline.py",
    "tools/benchmark/generate_spatial_questions.py",
    "tools/eval/evaluate_clevr_questions.py",
    "tools/eval/rescore_eval_run.py",
    "tools/eval/replay_parser_eval.py",
    "tools/eval/evaluate_scene_graph_quality.py",
    "tools/ablation/run_mask_ablation_eval.py",
    "tools/ablation/run_graph_fidelity_ablation.py",
    "tools/paper/plot_graph_sparsification.py",
    "tools/train/train_shape_classifier.py",
    "tools/train/evaluate_shape_classifier.py",
    "tools/setup/clone_external.py",
    "tools/setup/download_checkpoints.py",
    "examples/inference_example.py",
]


@pytest.mark.parametrize("script", ENTRY_POINTS)
def test_help(script):
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, script, "--help"], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "usage" in proc.stdout.lower()
