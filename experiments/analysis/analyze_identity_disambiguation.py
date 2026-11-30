#!/usr/bin/env python3
"""Simulate Strategy 5 multi-candidate identity association (analysis only)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.mask_association_strategies import (
    MATCH_DIST_PX,
    PredMask,
    mask_pixel_centroid,
    match_masks_to_gt,
    match_masks_to_gt_two_pass,
    AssociationStrategy,
)
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.benchmark.node_recall import _gt_centroids
from graphspar3d.utils.spatial_relations import load_masks_for_objects

UNDER_DET_ORACLE_PP = 3.43
TOTAL_MISSED_BASELINE = 114
D_MEASURED_BENCHMARK_PP = 0.10
D_RECOVERED = 64
PROPAGATION_HAIRCUT = D_MEASURED_BENCHMARK_PP / max(D_RECOVERED / TOTAL_MISSED_BASELINE * UNDER_DET_ORACLE_PP, 1e-6)


@dataclass
class PredCandidate:
    pred_id: str
    mask: np.ndarray
    bbox: List[float]
    shape: str = "unknown"
    color: str = "unknown"
    size: str = "unknown"
    depth_z: float = 0.0
    sam_score: float = 0.0
    confidence: float = 0.0

    def centroid(self) -> Tuple[float, float]:
        return mask_pixel_centroid(self.mask)


def _load_image_data(folder: Path) -> Optional[dict]:
    masks_path = folder / "01_masks" / "masks.json"
    attr_path = folder / "02_attributes" / "attributes.json"
    geom_path = folder / "03_geometry" / "objects_3d.json"
    sg_path = folder / "05_scene_graph" / "scene_graph.json"
    if not sg_path.is_file():
        sg_path = folder / "scene_graph.json"
    if not masks_path.is_file():
        return None
    masks_payload = json.loads(masks_path.read_text(encoding="utf-8"))
    masks_list = masks_payload.get("masks", [])
    img_h, img_w = masks_payload.get("image_size", [320, 480])
    object_masks = load_masks_for_objects(masks_list, folder / "01_masks", (img_h, img_w))

    attr_by_id: Dict[str, dict] = {}
    if attr_path.is_file():
        for a in json.loads(attr_path.read_text(encoding="utf-8")).get("objects", []):
            attr_by_id[a["id"]] = a

    geom_by_id: Dict[str, dict] = {}
    if geom_path.is_file():
        geom_by_id = json.loads(geom_path.read_text(encoding="utf-8")).get("objects", {})

    sg = json.loads(sg_path.read_text(encoding="utf-8")) if sg_path.is_file() else {"nodes": []}
    node_by_id = {n["id"]: n for n in sg.get("nodes", [])}

    preds: List[PredCandidate] = []
    for m in masks_list:
        pid = m["id"]
        if pid not in object_masks:
            continue
        attr = attr_by_id.get(pid, {})
        geom = geom_by_id.get(pid, {})
        node = node_by_id.get(pid, {})
        conf_raw = attr.get("confidence", node.get("confidence", 0.5))
        if isinstance(conf_raw, dict):
            conf_val = float(conf_raw.get("existence", 0.5))
        else:
            conf_val = float(conf_raw or 0.5)
        preds.append(
            PredCandidate(
                pred_id=pid,
                mask=object_masks[pid],
                bbox=m.get("bbox", [0, 0, 1, 1]),
                shape=str(attr.get("shape") or node.get("shape") or "unknown").lower(),
                color=str(attr.get("color") or node.get("color") or "unknown").lower(),
                size=str(attr.get("size") or attr.get("size_prediction") or node.get("size") or "unknown").lower(),
                depth_z=float(geom.get("centroid", [0, 0, 0])[2] if geom.get("centroid") else node.get("z", 0.0)),
                sam_score=float(m.get("score", m.get("sam_score", 0.0))),
                confidence=conf_val,
            )
        )
    return {
        "preds": preds,
        "masks_list": masks_list,
        "scene_graph": sg,
        "img_h": img_h,
        "img_w": img_w,
    }


def _gt_inside_mask(px: float, py: float, mask: np.ndarray) -> bool:
    ix, iy = int(round(px)), int(round(py))
    h, w = mask.shape
    return 0 <= iy < h and 0 <= ix < w and bool(mask[iy, ix])


def _pair_cost(
    pred: PredCandidate,
    gx: float,
    gy: float,
    gt_obj: dict,
    *,
    use_attributes: bool,
    depth_weight: float = 0.15,
) -> float:
    cx, cy = pred.centroid()
    dist = float(np.hypot(gx - cx, gy - cy))
    inside = _gt_inside_mask(gx, gy, pred.mask)
    if dist > MATCH_DIST_PX and not inside:
        return 1e6

    cost = dist
    if use_attributes:
        gt_shape = str(gt_obj.get("shape", "unknown")).lower()
        gt_color = str(gt_obj.get("color", "unknown")).lower()
        gt_size = str(gt_obj.get("size", "unknown")).lower()
        gt_depth = float(gt_obj["pixel_coords"][2])

        if pred.shape != "unknown" and pred.shape != gt_shape:
            cost += 18.0
        if pred.color != "unknown" and pred.color != gt_color:
            cost += 14.0
        if pred.size not in ("unknown", "") and pred.size != gt_size:
            cost += 8.0
        if pred.depth_z > 0 and gt_depth > 0:
            cost += depth_weight * abs(pred.depth_z - gt_depth) * 10.0
        if inside:
            cost -= 6.0
        cost -= 4.0 * pred.sam_score
        cost -= 2.0 * pred.confidence
    return cost


def _hungarian_match(
    preds: List[PredCandidate],
    gt_objects: List[dict],
    *,
    top_k: int,
    use_attributes: bool,
    candidate_pool: str = "distance",
) -> Tuple[int, int, int, List[dict]]:
    """Global one-to-one assignment with optional top-k candidate restriction."""
    n_p, n_g = len(preds), len(gt_objects)
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g, []

    gt_points = [(gi, float(o["pixel_coords"][0]), float(o["pixel_coords"][1]), o) for gi, o in enumerate(gt_objects)]

    allowed: Set[Tuple[int, int]] = set()
    for gi, gx, gy, gobj in gt_points:
        scored: List[Tuple[float, int]] = []
        for pi, pred in enumerate(preds):
            inside = _gt_inside_mask(gx, gy, pred.mask)
            cx, cy = pred.centroid()
            dist = float(np.hypot(gx - cx, gy - cy))
            if candidate_pool == "inside_or_dist" and not inside and dist > MATCH_DIST_PX:
                continue
            if candidate_pool == "inside_only" and not inside:
                continue
            scored.append((dist if not inside else 0.0, pi))
        scored.sort(key=lambda x: x[0])
        for _, pi in scored[:top_k]:
            allowed.add((pi, gi))

    cost = np.full((n_p, n_g), 1e6, dtype=np.float64)
    for pi, pred in enumerate(preds):
        for gi, gx, gy, gobj in gt_points:
            if top_k < n_p and (pi, gi) not in allowed:
                continue
            c = _pair_cost(pred, gx, gy, gobj, use_attributes=use_attributes)
            cost[pi, gi] = c

    ri, cj = linear_sum_assignment(cost)
    matches: List[dict] = []
    for i, j in zip(ri, cj):
        if cost[i, j] < 1e5:
            matches.append({
                "pred_id": preds[i].pred_id,
                "gt_index": j,
                "cost": round(float(cost[i, j]), 3),
            })
    tp = len(matches)
    return tp, n_p - tp, n_g - tp, matches


def _eval_all(
    eval_dir: Path,
    scenes_by_index: dict,
    image_filenames: List[str],
    matcher,
) -> dict:
    total_tp = total_fp = total_fn = 0
    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        data = _load_image_data(folder)
        if data is None:
            continue
        scene = next(s for s in scenes_by_index.values() if s["image_filename"] == image_fn)
        tp, fp, fn, _ = matcher(data["preds"], scene["objects"])
        total_tp += tp
        total_fp += fp
        total_fn += fn
    n_gt = total_tp + total_fn
    n_pred = total_tp + total_fp
    return {
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "object_recall": round(total_tp / max(n_gt, 1), 4),
        "object_precision": round(total_tp / max(n_pred, 1), 4),
    }


def _est_benchmark_pp(recovered_delta: int) -> Tuple[float, float]:
    optimistic = UNDER_DET_ORACLE_PP * recovered_delta / TOTAL_MISSED_BASELINE
    conservative = optimistic * PROPAGATION_HAIRCUT
    return round(optimistic, 2), round(conservative, 2)


def _analyze_missed_after_d(
    eval_dir: Path,
    scenes_by_index: dict,
    image_filenames: List[str],
    baseline_matches_by_image: Dict[str, Set[int]],
) -> List[dict]:
    rows = []
    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        data = _load_image_data(folder)
        if data is None:
            continue
        scene = next(s for s in scenes_by_index.values() if s["image_filename"] == image_fn)
        gt_objects = scene["objects"]
        preds = data["preds"]
        matched_gt = baseline_matches_by_image.get(image_fn, set())

        pred_masks = [PredMask(p.pred_id, p.mask, p.bbox) for p in preds]
        gt_points = [(gi, gx, gy) for gi, gx, gy in _gt_centroids(gt_objects)]
        _, _, _, d_matches = match_masks_to_gt_two_pass(pred_masks, gt_points)
        d_matched_gt = {m["gt_index"] for m in d_matches}
        pred_to_gt_d = {m["pred_id"]: m["gt_index"] for m in d_matches}

        for gi, obj in enumerate(gt_objects):
            if gi in d_matched_gt:
                continue
            gx, gy, gz = [float(v) for v in obj["pixel_coords"]]
            candidates = []
            for pred in preds:
                inside = _gt_inside_mask(gx, gy, pred.mask)
                cx, cy = pred.centroid()
                dist = float(np.hypot(gx - cx, gy - cy))
                shape_ok = pred.shape == str(obj.get("shape", "")).lower()
                color_ok = pred.color == str(obj.get("color", "")).lower()
                candidates.append({
                    "pred_id": pred.pred_id,
                    "dist_px": round(dist, 2),
                    "inside_mask": inside,
                    "shape_ok": shape_ok,
                    "color_ok": color_ok,
                    "assigned_gt": pred_to_gt_d.get(pred.pred_id),
                })
            candidates.sort(key=lambda c: (not c["inside_mask"], c["dist_px"]))
            correct_exists = any(
                c["inside_mask"] and c["dist_px"] <= MATCH_DIST_PX
                for c in candidates
            )
            attr_correct_exists = any(
                c["inside_mask"] and c["shape_ok"] and c["color_ok"]
                for c in candidates
            )
            winner = candidates[0] if candidates else None
            why = "no_candidate_near_gt"
            if winner and winner["inside_mask"] and winner["dist_px"] > MATCH_DIST_PX:
                why = "inside_mask_but_centroid_too_far"
            elif winner and not winner["inside_mask"]:
                why = "no_inside_mask"
            elif winner and winner.get("assigned_gt") is not None:
                why = "greedy_mask_stolen_by_other_gt"
            rows.append({
                "image_filename": image_fn,
                "gt_index": gi,
                "label": f"{obj['size']} {obj['color']} {obj['shape']}",
                "correct_candidate_exists": correct_exists,
                "attr_correct_candidate_exists": attr_correct_exists,
                "top3_candidates": candidates[:3],
                "why_wrong_wins": why,
            })
    return rows


def _analyze_equal_count_mismatches(
    eval_dir: Path,
    scenes_by_index: dict,
    failures: List[dict],
    matcher_attr_top3,
) -> dict:
    sg_fails = [f for f in failures if f.get("root_cause") == "E_scene_graph_construction"]
    equal_count = [f for f in sg_fails if "equal count" in str(f.get("root_detail", "")).lower()
                   or (f.get("pred_node_count") == f.get("gt_node_count"))]
    # dedupe by image
    seen_images: Set[str] = set()
    records = []
    identity_fixable = 0
    attr_only = 0
    for fail in sg_fails:
        img = fail["image_filename"]
        if img in seen_images:
            continue
        folder = eval_dir / image_folder_name(img)
        data = _load_image_data(folder)
        if data is None:
            continue
        scene = scenes_by_index.get(fail.get("image_index"))
        if not scene:
            continue
        seen_images.add(img)
        gt_objects = scene["objects"]
        if len(data["preds"]) != len(gt_objects):
            continue

        # Baseline bbox Hungarian
        tp_bbox, _, _, matches_bbox = _hungarian_match(
            data["preds"], gt_objects, top_k=999, use_attributes=False, candidate_pool="distance",
        )
        tp_attr, _, _, matches_attr = matcher_attr_top3(data["preds"], gt_objects)

        gt_sets_bbox = {m["gt_index"] for m in matches_bbox}
        gt_sets_attr = {m["gt_index"] for m in matches_attr}
        perfect_attr_labels = 0
        for m in matches_attr:
            pred = next(p for p in data["preds"] if p.pred_id == m["pred_id"])
            gobj = gt_objects[m["gt_index"]]
            if pred.shape == str(gobj["shape"]).lower() and pred.color == str(gobj["color"]).lower():
                perfect_attr_labels += 1

        if tp_attr > tp_bbox:
            identity_fixable += 1
        elif tp_attr == tp_bbox and perfect_attr_labels > tp_bbox:
            attr_only += 1

        records.append({
            "image_filename": img,
            "pred_count": len(data["preds"]),
            "tp_bbox_hungarian": tp_bbox,
            "tp_attr_top3": tp_attr,
            "perfect_attr_pairs": perfect_attr_labels,
        })

    return {
        "total_sg_failures": len(sg_fails),
        "unique_equal_count_images": len(records),
        "identity_assignment_improves_tp": identity_fixable,
        "attr_label_improves_only": attr_only,
        "records_sample": records[:20],
    }


def _analyze_phantoms(
    eval_dir: Path,
    scenes_by_index: dict,
    image_filenames: List[str],
    baseline_matches: Dict[str, Dict[str, int]],
) -> dict:
    from graphspar3d.benchmark.analysis.extra_node_analysis import collect_extra_nodes

    extras = collect_extra_nodes(eval_dir, scenes_by_index, image_filenames, limit=9999)
    full_fps = [e for e in extras if e.category == "full_object_false_positive"]

    steals_identity = 0
    near_gt_duplicate = 0
    in_graph = 0
    fixable_by_topk = 0

    for e in full_fps:
        in_graph += 1
        if e.features.get("label_duplicates_gt") or e.features.get("duplicate_label"):
            near_gt_duplicate += 1
        # phantom assigned to GT in baseline greedy match?
        img_map = baseline_matches.get(e.image_filename, {})
        if e.object_id in img_map:
            steals_identity += 1
        if e.features.get("dist_to_nearest_gt_px", 999) < MATCH_DIST_PX:
            fixable_by_topk += 1

    return {
        "total_extra_nodes": len(extras),
        "full_object_phantoms": len(full_fps),
        "duplicate_label_near_gt": near_gt_duplicate,
        "participate_in_graph": in_graph,
        "steal_greedy_identity_assignment": steals_identity,
        "within_match_radius_px": fixable_by_topk,
        "background_fragments": sum(1 for e in extras if e.category == "background_fragment"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500")
    parser.add_argument("--out_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500" / "identity_disambiguation_analysis")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    _, by_image, _ = load_filtered_spatial_questions(
        resolve_spatial_questions_path(cfg), "clevr", "val",
    )
    image_filenames = sorted(by_image.keys())[:500]
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }
    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Strategy simulations ---
    variants = {}

    def _two_pass(preds, gt_objects):
        pm = [PredMask(p.pred_id, p.mask, p.bbox) for p in preds]
        gp = [(gi, float(o["pixel_coords"][0]), float(o["pixel_coords"][1])) for gi, o in enumerate(gt_objects)]
        return match_masks_to_gt_two_pass(pm, gp)

    variants["baseline_D_two_pass_greedy"] = _eval_all(
        eval_dir, scenes, image_filenames, _two_pass,
    )

    variants["hungarian_dist_only"] = _eval_all(
        eval_dir, scenes, image_filenames,
        lambda preds, gt: _hungarian_match(preds, gt, top_k=999, use_attributes=False),
    )

    for k in (2, 3, 5):
        variants[f"top{k}_attr_hungarian"] = _eval_all(
            eval_dir, scenes, image_filenames,
            lambda preds, gt, kk=k: _hungarian_match(
                preds, gt, top_k=kk, use_attributes=True, candidate_pool="inside_or_dist",
            ),
        )

    variants["top3_attr_inside_only"] = _eval_all(
        eval_dir, scenes, image_filenames,
        lambda preds, gt: _hungarian_match(
            preds, gt, top_k=3, use_attributes=True, candidate_pool="inside_only",
        ),
    )

    variants["global_attr_all_candidates"] = _eval_all(
        eval_dir, scenes, image_filenames,
        lambda preds, gt: _hungarian_match(
            preds, gt, top_k=999, use_attributes=True, candidate_pool="inside_or_dist",
        ),
    )

    baseline = variants["baseline_D_two_pass_greedy"]
    for name, row in variants.items():
        delta_fn = baseline["false_negatives"] - row["false_negatives"]
        delta_fp = row["false_positives"] - baseline["false_positives"]
        opt, con = _est_benchmark_pp(delta_fn)
        row["delta_recall_pp"] = round((row["object_recall"] - baseline["object_recall"]) * 100, 2)
        row["delta_precision_pp"] = round((row["object_precision"] - baseline["object_precision"]) * 100, 2)
        row["recovered_vs_D"] = delta_fn
        row["extra_fp_vs_D"] = delta_fp
        row["est_benchmark_gain_pp_optimistic"] = opt
        row["est_benchmark_gain_pp_conservative"] = con

    # --- Missed GT deep dive (after D) ---
    baseline_matches_by_image: Dict[str, Set[int]] = {}
    baseline_pred_to_gt: Dict[str, Dict[str, int]] = {}
    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        data = _load_image_data(folder)
        if data is None:
            continue
        scene = next(s for s in scenes.values() if s["image_filename"] == image_fn)
        pm = [PredMask(p.pred_id, p.mask, p.bbox) for p in data["preds"]]
        gp = [(gi, float(o["pixel_coords"][0]), float(o["pixel_coords"][1])) for gi, o in enumerate(scene["objects"])]
        _, _, _, matches = match_masks_to_gt_two_pass(pm, gp)
        baseline_matches_by_image[image_fn] = {m["gt_index"] for m in matches}
        baseline_pred_to_gt[image_fn] = {m["pred_id"]: m["gt_index"] for m in matches}

    missed_rows = _analyze_missed_after_d(eval_dir, scenes, image_filenames, baseline_matches_by_image)
    missed_summary = {
        "total_missed_after_D": len(missed_rows),
        "correct_candidate_exists": sum(1 for r in missed_rows if r["correct_candidate_exists"]),
        "attr_correct_candidate_exists": sum(1 for r in missed_rows if r["attr_correct_candidate_exists"]),
        "why_wrong_wins": dict(Counter(r["why_wrong_wins"] for r in missed_rows)),
    }

    # --- Equal-count mismatches ---
    failure_path = eval_dir / "failure_analysis" / "failure_analysis.json"
    failures = json.loads(failure_path.read_text())["failed_questions"] if failure_path.is_file() else []

    def _top3_attr(preds, gt):
        return _hungarian_match(preds, gt, top_k=3, use_attributes=True, candidate_pool="inside_or_dist")

    equal_count = _analyze_equal_count_mismatches(eval_dir, scenes, failures, _top3_attr)

    # --- Phantoms ---
    phantom_summary = _analyze_phantoms(eval_dir, scenes, image_filenames, baseline_pred_to_gt)

    # --- Failure taxonomy from failure_analysis ---
    fail_summary = json.loads(failure_path.read_text())["summary"] if failure_path.is_file() else {}
    root_causes = json.loads(failure_path.read_text()).get("root_cause_counts", {}) if failure_path.is_file() else {}
    root_gains = json.loads(failure_path.read_text()).get("root_cause_estimated_gain", {}) if failure_path.is_file() else {}

    # --- Comparison table ---
    comparisons = [
        {
            "improvement": "Strategy 5 top3 attr Hungarian",
            "est_gain_pp_conservative": variants["top3_attr_hungarian"]["est_benchmark_gain_pp_conservative"],
            "est_gain_pp_optimistic": variants["top3_attr_hungarian"]["est_benchmark_gain_pp_optimistic"],
            "complexity": "Medium",
            "risk": "Medium",
        },
        {
            "improvement": "Strategy 5 global attr Hungarian",
            "est_gain_pp_conservative": variants["global_attr_all_candidates"]["est_benchmark_gain_pp_conservative"],
            "est_gain_pp_optimistic": variants["global_attr_all_candidates"]["est_benchmark_gain_pp_optimistic"],
            "complexity": "Medium",
            "risk": "Medium",
        },
        {
            "improvement": "Selective phantom filter (40 harmful)",
            "est_gain_pp_conservative": 0.47,
            "est_gain_pp_optimistic": 0.91,
            "complexity": "Low",
            "risk": "Medium",
            "evidence": "roadmap phase1: 91 Q fixed, 40 harmful only",
        },
        {
            "improvement": "Perfect shape+color oracle",
            "est_gain_pp_conservative": 1.03,
            "est_gain_pp_optimistic": 1.88,
            "complexity": "High",
            "risk": "High",
            "evidence": "phase3 attribute counterfactual",
        },
        {
            "improvement": "Strategy D full pipeline (measured replay)",
            "est_gain_pp_conservative": 0.10,
            "est_gain_pp_optimistic": 1.06,
            "complexity": "Low",
            "risk": "Low",
            "evidence": "milestone_validation.json",
        },
    ]
    comparisons.sort(key=lambda x: -x["est_gain_pp_conservative"])

    report = {
        "eval_dir": str(eval_dir),
        "num_images": len(image_filenames),
        "baseline_accuracy": fail_summary.get("overall_accuracy", 0.891),
        "propagation_haircut_note": f"D measured {D_MEASURED_BENCHMARK_PP}pp / {D_RECOVERED} recovered → haircut {PROPAGATION_HAIRCUT:.3f}",
        "simulation_variants": variants,
        "missed_gt_after_D": missed_summary,
        "missed_gt_cases": missed_rows,
        "equal_count_mismatch": equal_count,
        "phantom_summary": phantom_summary,
        "failure_root_causes": root_causes,
        "failure_root_gains": root_gains,
        "comparisons_ranked": comparisons,
    }
    (out_dir / "identity_disambiguation_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["# Identity Disambiguation Analysis (Strategy 5)", ""]
    md.append("## Simulation variants (mask-level)")
    md.append("")
    md.append("| Variant | Recall | Precision | Δ recall | Δ prec | Recovered vs D | Extra FP | Est bench (cons) |")
    md.append("|---------|-------:|----------:|---------:|-------:|---------------:|---------:|-----------------:|")
    for name, row in variants.items():
        md.append(
            f"| `{name}` | {row['object_recall']:.2%} | {row['object_precision']:.2%} | "
            f"{row['delta_recall_pp']:+.2f}pp | {row['delta_precision_pp']:+.2f}pp | "
            f"{row['recovered_vs_D']} | {row['extra_fp_vs_D']:+d} | {row['est_benchmark_gain_pp_conservative']:+.2f}pp |"
        )
    md.extend(["", "## Missed GT after D (n={})".format(len(missed_rows)), ""])
    for k, v in missed_summary.items():
        if k != "why_wrong_wins":
            md.append(f"- **{k}**: {v}")
    md.append(f"- **why_wrong_wins**: {missed_summary['why_wrong_wins']}")
    md.extend(["", "## Ranked comparisons", ""])
    md.append("| Rank | Improvement | Est Gain (cons) | Complexity | Risk |")
    md.append("|-----:|-------------|----------------:|------------|------|")
    for i, c in enumerate(comparisons, 1):
        md.append(f"| {i} | {c['improvement']} | {c['est_gain_pp_conservative']:+.2f}pp | {c['complexity']} | {c['risk']} |")

    (out_dir / "identity_disambiguation_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({
        "variants": {k: {kk: v[kk] for kk in (
            "object_recall", "object_precision", "delta_recall_pp", "delta_precision_pp",
            "recovered_vs_D", "extra_fp_vs_D", "est_benchmark_gain_pp_conservative",
        )} for k, v in variants.items()},
        "missed_summary": missed_summary,
        "equal_count": equal_count,
        "phantom_summary": phantom_summary,
        "comparisons": comparisons,
        "report": str(out_dir / "identity_disambiguation_analysis.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
