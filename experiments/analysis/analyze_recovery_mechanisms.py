#!/usr/bin/env python3
"""Analyze which recovery mechanisms create extra masks vs recover GT (n50 sample)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.mask_proposal_eval import compute_mask_proposal_recall
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.benchmark.node_recall import _gt_centroids, _match_objects
from graphspar3d.utils.spatial_relations import load_masks_for_objects

MATCH_DIST_PX = 28.0
NEW_MASK_IOU = 0.35


def _bbox_centroid(bbox: List[float]) -> Tuple[float, float]:
    return (float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    if inter == 0:
        return 0.0
    union = int((a | b).sum())
    return inter / max(union, 1)


def _load_masks(folder: Path) -> Tuple[List[dict], Dict[str, np.ndarray], Tuple[int, int]]:
    payload = json.loads((folder / "01_masks" / "masks.json").read_text(encoding="utf-8"))
    masks = payload.get("masks", [])
    h, w = payload.get("image_size", [320, 480])
    om = load_masks_for_objects(masks, folder / "01_masks", (h, w))
    return masks, om, (h, w)


def _find_new_masks(
    base_masks: List[dict],
    base_om: Dict[str, np.ndarray],
    rec_masks: List[dict],
    rec_om: Dict[str, np.ndarray],
) -> List[dict]:
    """Recovery masks with low IoU to every baseline mask."""
    new_rows = []
    for m in rec_masks:
        rid = m["id"]
        rmask = rec_om.get(rid)
        if rmask is None:
            continue
        best_iou = 0.0
        for bm in base_masks:
            bmask = base_om.get(bm["id"])
            if bmask is None:
                continue
            best_iou = max(best_iou, _mask_iou(rmask, bmask))
        if best_iou < NEW_MASK_IOU:
            cx, cy = _bbox_centroid(m["bbox"])
            new_rows.append({
                "id": rid,
                "bbox": m["bbox"],
                "mask_area": m.get("mask_area", m.get("area", 0)),
                "sam_score": m.get("sam_score", 0.0),
                "centroid": (cx, cy),
                "best_baseline_iou": round(best_iou, 4),
            })
    return new_rows


def _classify_vs_gt(
    new_masks: List[dict],
    gt_objects: List[dict],
    matched_gt_indices: set,
) -> Tuple[List[dict], List[dict]]:
    """Split new masks into recovered GT (TP) vs extra FP."""
    gt_centroids = _gt_centroids(gt_objects)
    recovered, extra = [], []
    for nm in new_masks:
        cx, cy = nm["centroid"]
        best_gi, best_d = None, 999.0
        for gi, (_, gx, gy) in enumerate(gt_centroids):
            d = float(np.hypot(cx - gx, cy - gy))
            if d < best_d:
                best_d, best_gi = d, gi
        if best_gi is not None and best_d <= MATCH_DIST_PX and best_gi not in matched_gt_indices:
            nm["gt_index"] = best_gi
            nm["gt_dist_px"] = round(best_d, 2)
            nm["gt_label"] = (
                f"{gt_objects[best_gi]['size']} {gt_objects[best_gi]['color']} "
                f"{gt_objects[best_gi]['shape']}"
            )
            recovered.append(nm)
            matched_gt_indices.add(best_gi)
        else:
            nm["nearest_gt_dist_px"] = round(best_d, 2) if best_gi is not None else 999.0
            extra.append(nm)
    return recovered, extra


def _sum_mechanism_reports(per_image: List[dict]) -> dict:
    keys = {
        "amg_dense_base": "num_masks",  # placeholder — computed separately
        "multiscale": ("small_object", "multiscale", "added"),
        "cc_proposals": ("small_object", "cc_proposals", "added"),
        "second_pass": ("small_object", "recovered"),
        "coverage_recovery": ("small_object", "coverage_recovery", "recovered"),
        "occlusion_proxy": ("small_object", "occlusion_proxy", "recovered"),
        "depth_gap": ("depth_gap", "added"),
    }
    totals = defaultdict(int)
    for row in per_image:
        so = row.get("small_object", {})
        totals["multiscale"] += int(so.get("multiscale", {}).get("added", 0))
        totals["cc_proposals"] += int(so.get("cc_proposals", {}).get("added", 0))
        totals["second_pass"] += int(so.get("recovered", 0))
        totals["coverage_recovery"] += int(so.get("coverage_recovery", {}).get("recovered", 0))
        totals["occlusion_proxy"] += int(so.get("occlusion_proxy", {}).get("recovered", 0))
        totals["depth_gap"] += int(row.get("depth_gap", {}).get("added", 0))
    return dict(totals)


def main() -> int:
    baseline_dir = PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500"
    recovery_dir = PROJECT_ROOT / "outputs" / "under_detection_recovery" / "n50"
    summary_path = recovery_dir / "stage01_recovery_summary.json"
    if not summary_path.is_file():
        print(f"Missing {summary_path}")
        return 1

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg = load_clevr_config(PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    _, by_image, _ = load_filtered_spatial_questions(
        resolve_spatial_questions_path(cfg), "clevr", "val",
    )
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }
    scene_by_fn = {s["image_filename"]: s for s in scenes.values()}

    images = sorted(
        row["image_filename"] for row in summary.get("per_image_reports", [])
    )

    all_recovered: List[dict] = []
    all_extra: List[dict] = []
    per_image_rows = []
    baseline_missed_total = 0
    recovery_rescued_gt = 0

    for image_fn in images:
        base_folder = baseline_dir / image_folder_name(image_fn)
        rec_folder = recovery_dir / image_folder_name(image_fn)
        if not base_folder.is_dir() or not rec_folder.is_dir():
            continue

        base_masks, base_om, _ = _load_masks(base_folder)
        rec_masks, rec_om, _ = _load_masks(rec_folder)
        scene = scene_by_fn.get(image_fn)
        if scene is None:
            continue

        gt_objects = scene["objects"]
        gt_centroids = _gt_centroids(gt_objects)
        base_pred = [(m["id"], *_bbox_centroid(m["bbox"])) for m in base_masks]
        _, base_fp, base_fn, base_matches = _match_objects(base_pred, gt_centroids, MATCH_DIST_PX)
        rec_pred = [(m["id"], *_bbox_centroid(m["bbox"])) for m in rec_masks]
        _, rec_fp, rec_fn, rec_matches = _match_objects(rec_pred, gt_centroids, MATCH_DIST_PX)
        baseline_matched_gt = {m["gt_index"] for m in base_matches}
        recovery_matched_gt = {m["gt_index"] for m in rec_matches}
        rescued = baseline_matched_gt - recovery_matched_gt  # GT lost
        newly_matched = recovery_matched_gt - baseline_matched_gt  # GT gained
        baseline_missed_total += base_fn
        recovery_rescued_gt += len(newly_matched)

        new_masks = _find_new_masks(base_masks, base_om, rec_masks, rec_om)
        recovered, extra = _classify_vs_gt(list(new_masks), gt_objects, baseline_matched_gt)

        for r in recovered:
            r["image_filename"] = image_fn
        for e in extra:
            e["image_filename"] = image_fn
        all_recovered.extend(recovered)
        all_extra.extend(extra)

        per_image_rows.append({
            "image_filename": image_fn,
            "baseline_masks": len(base_masks),
            "recovery_masks": len(rec_masks),
            "baseline_fn": base_fn,
            "recovery_fn": rec_fn,
            "gt_newly_matched": len(newly_matched),
            "gt_lost": len(rescued),
            "net_new_masks": len(new_masks),
            "recovered_gt": len(recovered),
            "extra_fp": len(extra),
        })

    mechanism_added = _sum_mechanism_reports(summary.get("per_image_reports", []))

    baseline_recall = compute_mask_proposal_recall(
        baseline_dir, scenes, images, stage="01_masks",
    )
    recovery_recall = compute_mask_proposal_recall(
        recovery_dir, scenes, images, stage="01_masks",
    )
    b_agg = baseline_recall.get("aggregate", {})
    r_agg = recovery_recall.get("aggregate", {})

    # Mechanism ROI from reported additions (upper bound — may overlap)
    mechanism_roi = []
    for name, added in sorted(mechanism_added.items(), key=lambda x: -x[1]):
        if added <= 0:
            continue
        mechanism_roi.append({
            "mechanism": name,
            "reported_masks_added": added,
            "note": "Reported per-pass additions; not mutually exclusive",
        })

    # Estimate amg_dense_base as residual new masks not explained by named passes
    named_total = sum(mechanism_added.values())
    net_new_total = len(all_recovered) + len(all_extra)

    report = {
        "images_analyzed": len(per_image_rows),
        "baseline_aggregate": b_agg,
        "recovery_aggregate": r_agg,
        "gt_match_analysis": {
            "baseline_missed_gt": b_agg.get("total_missed_gt", 0),
            "recovery_missed_gt": r_agg.get("total_missed_gt", 0),
            "gt_newly_matched_count": recovery_rescued_gt,
            "net_missed_delta": r_agg.get("total_missed_gt", 0) - b_agg.get("total_missed_gt", 0),
        },
        "delta": {
            "missed_gt": r_agg.get("total_missed_gt", 0) - b_agg.get("total_missed_gt", 0),
            "extra_pred": r_agg.get("total_extra_pred", 0) - b_agg.get("total_extra_pred", 0),
            "recall_pp": round((r_agg.get("object_recall", 0) - b_agg.get("object_recall", 0)) * 100, 2),
            "precision_pp": round((r_agg.get("object_precision", 0) - b_agg.get("object_precision", 0)) * 100, 2),
        },
        "mask_diff_analysis": {
            "net_new_masks_iou_lt": NEW_MASK_IOU,
            "recovered_gt_from_new_masks": len(all_recovered),
            "extra_fp_from_new_masks": len(all_extra),
            "recovered_per_extra_mask": round(
                len(all_recovered) / max(len(all_extra), 1), 3,
            ),
        },
        "mechanism_reported_additions": mechanism_added,
        "mechanism_reported_total": named_total,
        "unattributed_net_new_estimate": max(0, net_new_total - named_total),
        "per_image": per_image_rows,
        "recovered_examples": all_recovered[:20],
        "extra_fp_examples": sorted(all_extra, key=lambda x: -x.get("mask_area", 0))[:20],
    }

    out_dir = recovery_dir / "recovery_mechanism_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "recovery_mechanism_analysis.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Stage01 Recovery Mechanism Analysis (n50)",
        "",
        "## Aggregate vs baseline (same 50 images)",
        "",
        f"| Metric | Baseline | Recovery | Delta |",
        f"|--------|----------:|---------:|------:|",
    ]
    for key in ("object_recall", "object_precision", "over_detection_rate", "under_detection_rate"):
        bv, rv = b_agg.get(key, 0), r_agg.get(key, 0)
        md_lines.append(f"| {key} | {bv:.2%} | {rv:.2%} | {rv - bv:+.2%} |")
    md_lines.extend([
        "",
        f"- Missed GT: {b_agg.get('total_missed_gt', 0)} → {r_agg.get('total_missed_gt', 0)}",
        f"- Extra preds: {b_agg.get('total_extra_pred', 0)} → {r_agg.get('total_extra_pred', 0)}",
        "",
        "## Net-new masks (IoU < {:.2f} vs baseline)".format(NEW_MASK_IOU),
        "",
        f"- Recovered GT: **{len(all_recovered)}**",
        f"- Extra FP: **{len(all_extra)}**",
        f"- Recovered/extra ratio: **{report['mask_diff_analysis']['recovered_per_extra_mask']:.3f}**",
        "",
        "## Reported per-mechanism mask additions (from stage01 logs)",
        "",
        "| Mechanism | Masks added |",
        "|-----------|------------:|",
    ])
    for name, added in sorted(mechanism_added.items(), key=lambda x: -x[1]):
        md_lines.append(f"| {name} | {added} |")
    md_lines.extend([
        "",
        f"Sum of reported additions: **{named_total}** (passes overlap; not additive)",
        f"Net-new masks from diff: **{net_new_total}**",
        "",
        "## Interpretation",
        "",
        "Run `experiments/analysis/run_recovery_isolation.py` for per-mechanism isolated ROI.",
    ])
    (out_dir / "recovery_mechanism_analysis.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(json.dumps({
        "recovered_gt": len(all_recovered),
        "extra_fp": len(all_extra),
        "ratio": report["mask_diff_analysis"]["recovered_per_extra_mask"],
        "mechanism_added": mechanism_added,
        "delta_extra_pred": report["delta"]["extra_pred"],
        "delta_missed_gt": report["delta"]["missed_gt"],
        "report": str(out_json),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
