#!/usr/bin/env python3
"""Analyze 94 centroid-mismatch cases and compare association strategies."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.mask_association_strategies import (
    MATCH_DIST_PX,
    AssociationStrategy,
    PredMask,
    gt_proximity_to_masks,
    match_masks_to_gt,
    pair_eligibility_score,
)
from graphspar3d.benchmark.analysis.missed_gt_analysis import collect_missed_gt_records
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.benchmark.node_recall import _gt_centroids
from graphspar3d.utils.spatial_relations import load_masks_for_objects

UNDER_DET_ORACLE_GAIN_PP = 3.43  # roadmap: perfect under-det recovery on 114 missed
TOTAL_MISSED_GT = 114


def _load_preds(folder: Path) -> tuple[list[PredMask], int, int]:
    payload = json.loads((folder / "01_masks" / "masks.json").read_text(encoding="utf-8"))
    masks_list = payload.get("masks", [])
    img_h, img_w = payload.get("image_size", [320, 480])
    object_masks = load_masks_for_objects(masks_list, folder / "01_masks", (img_h, img_w))
    preds = [
        PredMask(
            pred_id=m["id"],
            mask=object_masks[m["id"]],
            bbox=m["bbox"],
        )
        for m in masks_list
        if m["id"] in object_masks
    ]
    return preds, img_h, img_w


def _eval_strategy_all_images(
    eval_dir: Path,
    scenes_by_index: dict,
    image_filenames: list[str],
    strategy: AssociationStrategy,
) -> dict:
    total_tp = total_fp = total_fn = 0
    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        if not (folder / "01_masks" / "masks.json").is_file():
            continue
        scene = next(s for s in scenes_by_index.values() if s["image_filename"] == image_fn)
        preds, _, _ = _load_preds(folder)
        gt_points = [(gi, gx, gy) for gi, gx, gy in _gt_centroids(scene["objects"])]
        tp, fp, fn, _ = match_masks_to_gt(preds, gt_points, strategy)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    n_gt = total_tp + total_fn
    n_pred = total_tp + total_fp
    return {
        "strategy": strategy.value,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "object_recall": round(total_tp / max(n_gt, 1), 4),
        "object_precision": round(total_tp / max(n_pred, 1), 4),
        "delta_recall_pp": round(100.0 * (total_tp / max(n_gt, 1)), 4),  # filled vs baseline below
        "delta_precision_pp": round(100.0 * (total_tp / max(n_pred, 1)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500" / "association_strategy_analysis",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/clevr_spatialocc_10k.yaml")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    _, by_image, _ = load_filtered_spatial_questions(
        resolve_spatial_questions_path(cfg), "clevr", "val",
    )
    image_filenames = sorted(by_image.keys())
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }

    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_missed = collect_missed_gt_records(eval_dir, scenes, image_filenames)
    mismatch_cases = [r for r in all_missed if r.failure_mode == "mask_overlaps_centroid_mismatch"]

    case_rows = []
    strategy_recovery_on_cases: Counter = Counter()

    for rec in mismatch_cases:
        folder = eval_dir / image_folder_name(rec.image_filename)
        preds, _, _ = _load_preds(folder)
        prox = gt_proximity_to_masks(rec.pixel_x, rec.pixel_y, preds)

        per_strategy = {}
        for strat in AssociationStrategy:
            eligible = []
            for pred in preds:
                score = pair_eligibility_score(pred, rec.pixel_x, rec.pixel_y, strat)
                if score is not None:
                    eligible.append((score, pred.pred_id))
            eligible.sort(key=lambda x: x[0])
            per_strategy[strat.value] = {
                "eligible": len(eligible) > 0,
                "best_pred_id": eligible[0][1] if eligible else None,
                "best_score": round(eligible[0][0], 3) if eligible else None,
            }
            if eligible:
                strategy_recovery_on_cases[strat.value] += 1

        case_rows.append({
            "image_filename": rec.image_filename,
            "gt_index": rec.gt_index,
            "label": rec.label,
            "pixel_x": rec.pixel_x,
            "pixel_y": rec.pixel_y,
            "nearest_pred_dist_px": rec.nearest_pred_dist_px,
            "proximity": prox,
            "strategies": per_strategy,
        })

    proximity_summary = {
        "inside_mask": sum(1 for r in case_rows if r["proximity"]["inside_mask"]),
        "within_10px": sum(1 for r in case_rows if r["proximity"]["within_10px"]),
        "within_20px": sum(1 for r in case_rows if r["proximity"]["within_20px"]),
        "total_cases": len(case_rows),
    }

    # Full n500 strategy comparison
    strategy_results = []
    baseline_recall = baseline_precision = None
    for strat in AssociationStrategy:
        row = _eval_strategy_all_images(eval_dir, scenes, image_filenames, strat)
        if strat == AssociationStrategy.CENTROID_28:
            baseline_recall = row["object_recall"]
            baseline_precision = row["object_precision"]
        strategy_results.append(row)

    for row in strategy_results:
        row["delta_recall_pp"] = round((row["object_recall"] - baseline_recall) * 100, 2)
        row["delta_precision_pp"] = round((row["object_precision"] - baseline_precision) * 100, 2)
        row["recovered_vs_baseline_missed"] = row["false_negatives"]  # will fix below

    baseline_fn = next(r["false_negatives"] for r in strategy_results if r["strategy"] == AssociationStrategy.CENTROID_28.value)
    for row in strategy_results:
        row["recovered_vs_baseline_missed"] = baseline_fn - row["false_negatives"]
        row["extra_false_positives_vs_baseline"] = row["false_positives"] - next(
            r["false_positives"] for r in strategy_results if r["strategy"] == AssociationStrategy.CENTROID_28.value
        )

    # Benchmark gain estimate (linear scaling from under-det oracle)
    benchmark_estimates = []
    for row in strategy_results:
        recovered = row["recovered_vs_baseline_missed"]
        est_pp = round(UNDER_DET_ORACLE_GAIN_PP * recovered / TOTAL_MISSED_GT, 2)
        est_pp_conservative = round(est_pp * 0.55, 2)  # downstream propagation haircut
        benchmark_estimates.append({
            "strategy": row["strategy"],
            "proposal_recovered": recovered,
            "est_benchmark_gain_pp_optimistic": est_pp,
            "est_benchmark_gain_pp_conservative": est_pp_conservative,
        })

    report = {
        "centroid_mismatch_cases": len(mismatch_cases),
        "proximity_summary_94_cases": {
            k: {**{"count": v}, "pct": round(100.0 * v / max(len(case_rows), 1), 1)}
            for k, v in proximity_summary.items()
            if k != "total_cases"
        },
        "per_case_strategy_eligibility": dict(strategy_recovery_on_cases),
        "full_eval_strategies": strategy_results,
        "benchmark_gain_estimates": benchmark_estimates,
        "baseline": {
            "object_recall": baseline_recall,
            "object_precision": baseline_precision,
            "missed_gt": baseline_fn,
        },
        "cases": case_rows,
        "notes": {
            "A": "BBox centroid distance < 28px (current)",
            "B": "GT pixel inside mask",
            "C": "Point-to-mask distance < 28px",
            "D": "Mask pixel centroid distance < 28px",
            "E": "Convex-hull (shape-completed) centroid distance < 28px",
            "benchmark_scaling": f"{UNDER_DET_ORACLE_GAIN_PP}pp oracle over {TOTAL_MISSED_GT} missed GT, ×0.55 haircut",
        },
    }
    (out_dir / "association_strategy_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Association Strategy Analysis (94 centroid-mismatch cases)",
        "",
        f"## GT proximity (n={len(case_rows)})",
        "",
        f"- Inside mask: **{proximity_summary['inside_mask']}** ({100*proximity_summary['inside_mask']/len(case_rows):.1f}%)",
        f"- Within 10px of mask: **{proximity_summary['within_10px']}**",
        f"- Within 20px of mask: **{proximity_summary['within_20px']}**",
        "",
        "## Strategy eligibility on 94 cases (single best mask exists)",
        "",
        "| Strategy | Cases recoverable |",
        "|----------|------------------:|",
    ]
    for strat, cnt in sorted(strategy_recovery_on_cases.items(), key=lambda x: -x[1]):
        md.append(f"| `{strat}` | {cnt} |")

    md.extend([
        "",
        "## Full n500 mask eval",
        "",
        "| Strategy | Recall | Precision | Δ recall | Δ precision | Recovered missed |",
        "|----------|-------:|----------:|---------:|------------:|-----------------:|",
    ])
    for row in strategy_results:
        md.append(
            f"| `{row['strategy']}` | {row['object_recall']:.2%} | {row['object_precision']:.2%} | "
            f"{row['delta_recall_pp']:+.2f}pp | {row['delta_precision_pp']:+.2f}pp | {row['recovered_vs_baseline_missed']} |"
        )

    md.extend(["", "## Estimated benchmark gain", ""])
    for est in benchmark_estimates:
        md.append(
            f"- `{est['strategy']}`: **+{est['est_benchmark_gain_pp_conservative']:.2f}pp** "
            f"(conservative) / +{est['est_benchmark_gain_pp_optimistic']:.2f}pp (optimistic); "
            f"{est['proposal_recovered']} proposal-level recoveries"
        )

    (out_dir / "association_strategy_analysis.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps({
        "proximity": proximity_summary,
        "case_eligibility": dict(strategy_recovery_on_cases),
        "strategies": [
            {k: r[k] for k in ("strategy", "object_recall", "object_precision", "delta_recall_pp",
                               "delta_precision_pp", "recovered_vs_baseline_missed")}
            for r in strategy_results
        ],
        "benchmark_estimates": benchmark_estimates,
        "report": str(out_dir / "association_strategy_analysis.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
