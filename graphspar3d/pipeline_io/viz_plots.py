"""Gated visualization writers (calibration, uncertainty)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from graphspar3d.pipeline_io.config import VizConfig, create_eval_dir
from graphspar3d.psg3d.uncertainty.calibration import calibration_curve_data

logger = logging.getLogger(__name__)


def render_calibration_artifacts(
    prob_graph: dict,
    viz_cfg: VizConfig,
    output_base: Path,
    *,
    labels_correct: Optional[list] = None,
) -> Optional[Path]:
    """
    Write uncertainty_distribution.png + calibration_curve.png under outputs/eval_<ts>/.

    Skipped when node count < viz_cfg.min_calib_samples (single-image runs).
    """
    nodes = prob_graph.get("nodes", [])
    n = len(nodes)
    if n < viz_cfg.min_calib_samples:
        logger.info(
            "Skipping calibration plots (%d samples < min_calib_samples=%d)",
            n, viz_cfg.min_calib_samples,
        )
        return None

    eval_dir = create_eval_dir(output_base)
    confs = [node["confidence"] for node in nodes]
    correct = labels_correct if labels_correct is not None else [True] * n

    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    labels = [node.get("label", node["id"])[:15] for node in nodes]
    ax.barh(labels, confs, color="#4466FF")
    ax.set_xlabel("Confidence")
    ax.set_title("Node Confidence Distribution")
    ax.set_xlim(0, 1.05)
    fig.savefig(eval_dir / "uncertainty_distribution.png", bbox_inches="tight")
    plt.close(fig)

    mean_confs, accs = calibration_curve_data(confs, [bool(c) for c in correct])
    if mean_confs:
        fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
        ax.plot(mean_confs, accs, "o-", color="#CC4444", label="Model")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title("Calibration Curve")
        ax.legend()
        fig.savefig(eval_dir / "calibration_curve.png", bbox_inches="tight")
        plt.close(fig)

    logger.info("Calibration plots → %s", eval_dir)
    return eval_dir
