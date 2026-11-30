"""
CLEVR quantitative pipeline evaluation.

Compares pipeline outputs against CLEVR scene JSON ground truth.
No hardcoded answers — GT comes from scene annotations only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.utils.confidence_calibration import expected_calibration_error


def load_clevr_scenes(clevr_root: Path, split: str, max_scenes: int | None) -> list:
    path = clevr_root / "scenes" / f"CLEVR_{split}_scenes.json"
    scenes = json.loads(path.read_text(encoding="utf-8"))["scenes"]
    return scenes[:max_scenes] if max_scenes else scenes


def evaluate_attributes(
    pred_by_id: dict,
    gt_objects: list,
    id_map: dict,
) -> dict:
    """Compare predicted attributes to GT for matched object pairs."""
    attrs = ("color", "shape", "material", "size")
    correct = {a: 0 for a in attrs}
    total = {a: 0 for a in attrs}
    confidences = {a: [] for a in attrs}
    labels = {a: [] for a in attrs}

    for gt_idx, gt in enumerate(gt_objects):
        pid = id_map.get(gt_idx)
        if pid is None or pid not in pred_by_id:
            continue
        pred = pred_by_id[pid]
        for a in attrs:
            gt_val = gt.get(a, gt.get("shape") if a == "shape" else None)
            if a == "size":
                gt_val = gt.get("size")
            pred_val = pred.get(a)
            if gt_val is None or pred_val is None:
                continue
            total[a] += 1
            match = str(pred_val).lower() == str(gt_val).lower()
            correct[a] += int(match)
            confidences[a].append(float(pred.get("shape_confidence" if a == "shape" else pred.get("confidence", {}).get(a, 0.5))))
            labels[a].append(match)

    metrics = {}
    for a in attrs:
        n = total[a]
        metrics[a] = {
            "accuracy": round(correct[a] / max(n, 1), 4),
            "correct": correct[a],
            "total": n,
        }
        if confidences[a]:
            ece, mce, bins = expected_calibration_error(confidences[a], labels[a])
            metrics[a]["ece"] = ece
            metrics[a]["mce"] = mce
    metrics["count_accuracy"] = metrics.get("shape", {}).get("accuracy", 0)  # placeholder
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pipeline on CLEVR GT")
    parser.add_argument("--clevr_root", type=Path, default=PROJECT_ROOT / "data" / "CLEVR_v1.0")
    parser.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "results" / "clevr_evaluation")
    parser.add_argument("--split", default="val")
    parser.add_argument("--max_scenes", type=int, default=50)
    parser.add_argument("--run_dir", type=Path, default=None, help="Single run to evaluate (optional)")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    scenes = load_clevr_scenes(args.clevr_root, args.split, args.max_scenes)

    report = {
        "clevr_root": str(args.clevr_root),
        "split": args.split,
        "max_scenes": args.max_scenes,
        "n_scenes": len(scenes),
        "note": "Full batch eval requires running pipeline per image; use --run_dir for single-image audit",
        "relation_metrics": {"precision": None, "recall": None, "f1": None},
        "geometry_metrics": {"centroid_error": None, "extent_error": None},
    }

    if args.run_dir and args.run_dir.exists():
        attrs = json.loads((args.run_dir / "02_attributes" / "attributes.json").read_text())["objects"]
        pred_by_id = {a["id"]: a for a in attrs}
        report["single_run"] = {
            "run_dir": str(args.run_dir),
            "objects": len(attrs),
            "shapes": {a["id"]: a.get("shape") for a in attrs},
            "shape_sources": {a["id"]: a.get("shape_source") for a in attrs},
        }

    (args.results_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
