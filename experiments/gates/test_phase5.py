"""Phase 5 gate test — probabilistic uncertainty."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from graphspar3d.core.scene_graph_io import load_scene_graph
from graphspar3d.psg3d.uncertainty.calibration import calibration_curve_data
from graphspar3d.psg3d.uncertainty.metrics import compute_uncertainty_metrics
from graphspar3d.psg3d.uncertainty.uncertainty_estimator import UncertaintyEstimator


def run_test(scene_graph_path: Path, output_dir: Path, run_dir: Path | None = None) -> bool:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = load_scene_graph(scene_graph_path)
    detections, masks = None, None
    if run_dir:
        det_p = Path(run_dir) / "01_detection" / "detections.json"
        mask_p = Path(run_dir) / "02_segmentation" / "masks.json"
        if det_p.exists():
            with open(det_p) as f:
                detections = json.load(f)
        if mask_p.exists():
            with open(mask_p) as f:
                masks = json.load(f)

    estimator = UncertaintyEstimator(detections=detections, masks=masks)
    prob_graph = estimator.build_probabilistic_graph(graph)
    with open(output_dir / "probabilistic_graph.json", "w") as f:
        json.dump(prob_graph, f, indent=2)

    assert len(prob_graph["nodes"]) == len(graph["nodes"])
    assert len(prob_graph["edges"]) == len(graph["edges"])
    for e in prob_graph["edges"]:
        assert "confidence" in e and "uncertainty" in e

    confs = [n["confidence"] for n in prob_graph["nodes"]]
    metrics = compute_uncertainty_metrics(confs, [True] * len(confs))
    with open(output_dir / "uncertainty_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Calibration curve
    mean_c, accs = calibration_curve_data(confs, [True] * len(confs))
    fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    if mean_c:
        ax.plot(mean_c, accs, "o-", color="#CC4444")
    ax.set_title("Calibration Curve")
    fig.savefig(output_dir / "calibration_curve.png", bbox_inches="tight")
    plt.close(fig)

    assert output_dir.joinpath("calibration_curve.png").exists()
    print(f"  ✓  Phase 5 PASSED (ECE={metrics['ece']}, nodes={len(prob_graph['nodes'])})")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_graph", default="outputs/run_20260606_155921/05_scene_graph/scene_graph.json")
    parser.add_argument("--run_dir", default="outputs/run_20260606_155921")
    parser.add_argument("--output_dir", default="outputs/test_phase5")
    args = parser.parse_args()
    ok = run_test(Path(args.scene_graph), Path(args.output_dir), Path(args.run_dir) if args.run_dir else None)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
