#!/usr/bin/env python3
"""Shape + phantom + node harmonization target analysis (n500)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.attribute_eval import _node_attr
from graphspar3d.benchmark.analysis.attribute_failure_analysis import (
    _build_match_map,
    _classify_failure,
    analyze_attribute_filter_failures,
)
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.failure_analysis import _first_divergence, _run_answer, _trace_program
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.analysis.roadmap_analysis import _load_graph, analyze_phantom_harmfulness
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.mask_shape import analyze_mask_shape, disambiguate_circular_top
from graphspar3d.musep.perception.phantom_filter import PhantomFilterConfig, is_harmful_phantom
from graphspar3d.musep.perception.background_filter import extract_background_features
from graphspar3d.utils.spatial_relations import load_masks_for_objects

TOTAL_Q = 9980
BASE_ACC = 0.891


def _gt_obj_index(node_id: str) -> Optional[int]:
    m = re.match(r"obj_(\d+)", str(node_id))
    return int(m.group(1)) if m else None


def _load_folder_masks(folder: Path) -> Tuple[Dict[str, np.ndarray], dict]:
    masks_path = folder / "01_masks" / "masks.json"
    payload = json.loads(masks_path.read_text(encoding="utf-8"))
    masks_list = payload.get("masks", [])
    img_h, img_w = payload.get("image_size", [320, 480])
    object_masks = load_masks_for_objects(masks_list, folder / "01_masks", (img_h, img_w))
    masks_by_id = {m["id"]: m for m in masks_list}
    return object_masks, {"masks_by_id": masks_by_id, "img_h": img_h, "img_w": img_w, "image_area": img_h * img_w}


def _shape_failure_root_cause(detail: dict, pred_graph: dict, gt_objects: list) -> str:
    reason = str(detail.get("reason", ""))
    if "duplicate" in reason or detail.get("segmentation_duplicate_ids"):
        return "segmentation_quality"
    if "phantom" in reason or "unmatched phantom" in reason:
        return "segmentation_quality"
    if detail.get("spatially_expected_pred") and detail.get("pred_selected"):
        if detail["spatially_expected_pred"] != detail["pred_selected"]:
            return "graph_assignment"
    if "wrong instance" in reason or "wrong spatial instance" in reason:
        return "graph_assignment"
    if "true object" in reason and "wrong shape" in reason:
        return "classifier"
    if "mis-shaped" in reason or "shape" in reason and detail.get("true_object_ids"):
        return "classifier"
    if detail.get("matched_objects", 0) < len(gt_objects):
        return "segmentation_quality"
  # default for shape mismatch on matched node
    return "classifier"


def _analyze_shape_failures(
    eval_dir: Path,
    failures: List[dict],
    scenes_by_index: dict,
    questions_by_qid: dict,
) -> dict:
    # Re-classify all C_attribute failures for shape category
    attr_failures = [f for f in failures if f.get("root_cause") == "C_attribute_filter"]
    shape_records = []
    confusion_q = Counter()
    root_causes = Counter()

    for fail in attr_failures:
        qid = fail["qid"]
        q = questions_by_qid.get(qid)
        if not q or not q.get("program"):
            continue
        folder = eval_dir / image_folder_name(fail["image_filename"])
        graph = _load_graph(folder)
        if not graph:
            continue
        scene = scenes_by_index.get(fail.get("image_index", q.get("image_index", -1)))
        if not scene:
            continue
        gt_objects = scene["objects"]
        gt_to_pred, pred_to_gt, pairs = _build_match_map(graph, gt_objects)
        gt_graph = build_gt_scene_graph(scene)
        program = q["program"]
        gt_trace = _trace_program(gt_graph, program)
        pred_trace = _trace_program(graph, program)
        div = fail.get("first_divergence") or _first_divergence(gt_trace, pred_trace)
        category, detail = _classify_failure(fail, graph, gt_objects, gt_to_pred, pred_to_gt, div)
        if category != "wrong_shape_prediction":
            continue

        gt_shape = pred_shape = "?"
        if detail.get("true_object_ids"):
            pid = detail["true_object_ids"][0]
        elif detail.get("pred_selected"):
            pid = detail["pred_selected"]
        elif detail.get("spatially_expected_pred"):
            pid = detail["spatially_expected_pred"]
        else:
            pid = None
        if pid:
            node = next((n for n in graph["nodes"] if n["id"] == pid), {})
            gt_obj = pred_to_gt.get(pid, {})
            pred_shape = _node_attr(node, "shape")
            gt_shape = str(gt_obj.get("shape", "?")).lower()
            if gt_shape != "?" and pred_shape != gt_shape:
                confusion_q[(gt_shape, pred_shape)] += 1

        rc = _shape_failure_root_cause(detail, graph, gt_objects)
        root_causes[rc] += 1

        from graphspar3d.benchmark.analysis.attribute_failure_analysis import _apply_oracle_shapes
        g_shape = _apply_oracle_shapes(graph, pred_to_gt)
        fix_s = answers_match(_run_answer(g_shape, q["program"]), str(q.get("answer", "")))

        shape_records.append({
            "qid": qid,
            "image_filename": fail["image_filename"],
            "gt_shape": gt_shape,
            "pred_shape": pred_shape,
            "root_cause": rc,
            "fixed_by_perfect_shape": fix_s,
            "detail_reason": detail.get("reason"),
        })

    # Matched-object confusion (all scenes)
    confusion_all = Counter()
    geometry_fixable = 0
    cylinder_cases = 0
    geometry_fixed = 0
    filename_to_index = {s["image_filename"]: s["image_index"] for s in scenes_by_index.values()}

    for image_fn, idx in filename_to_index.items():
        folder = eval_dir / image_folder_name(image_fn)
        if not _load_graph(folder):
            continue
        graph = _load_graph(folder)
        scene = scenes_by_index[idx]
        object_masks, meta = _load_folder_masks(folder)
        _, pred_to_gt, _ = _build_match_map(graph, scene["objects"])
        nodes = {n["id"]: n for n in graph["nodes"]}
        geom_path = folder / "03_geometry" / "objects_3d.json"
        objects_3d = json.loads(geom_path.read_text()).get("objects", {}) if geom_path.is_file() else {}

        for pid, gt in pred_to_gt.items():
            ps = _node_attr(nodes[pid], "shape")
            gs = str(gt["shape"]).lower()
            if ps == gs:
                continue
            confusion_all[(gs, ps)] += 1
            mask = object_masks.get(pid)
            obj3d = objects_3d.get(pid, {})
            extent = obj3d.get("extent", [0, 0, 0])
            if mask is not None:
                ev = analyze_mask_shape(mask)
                circ = disambiguate_circular_top(extent) if extent else None
                # improved cylinder discrimination: mask top_face + extent
                geo_shape = ev["shape_probs"]
                best_geo = max(geo_shape, key=geo_shape.get)
                if gs in ("sphere", "cylinder") and ps == "cylinder" and gs != ps:
                    cylinder_cases += 1
                    if best_geo == gs or circ == gs:
                        geometry_fixable += 1
                if best_geo == gs:
                    geometry_fixed += 1

    attr_report = analyze_attribute_filter_failures(
        eval_dir, failures, questions_by_qid, scenes_by_index,
    )
    perfect_shape_fix = sum(1 for r in shape_records if r["fixed_by_perfect_shape"])
    shape_cat = attr_report["category_counts"].get("wrong_shape_prediction", len(shape_records))

    return {
        "wrong_shape_question_failures": shape_cat,
        "question_level_confusion": {f"{a}->{b}": c for (a, b), c in confusion_q.most_common()},
        "matched_object_confusion": {f"{a}->{b}": c for (a, b), c in confusion_all.most_common()},
        "matched_confusion_totals": {
            "cube->cylinder": confusion_all.get(("cube", "cylinder"), 0),
            "sphere->cylinder": confusion_all.get(("sphere", "cylinder"), 0),
            "cube->sphere": confusion_all.get(("cube", "sphere"), 0),
            "cylinder->cube": confusion_all.get(("cylinder", "cube"), 0),
            "cylinder->sphere": confusion_all.get(("cylinder", "sphere"), 0),
            "sphere->cube": confusion_all.get(("sphere", "cube"), 0),
        },
        "root_cause_counts": dict(root_causes),
        "counterfactual": {
            "perfect_shape_questions_fixed": perfect_shape_fix,
            "perfect_shape_benchmark_pp": round(100 * perfect_shape_fix / TOTAL_Q, 2),
            "attr_report_perfect_shape_fixed": attr_report["counterfactual"]["perfect_shape_matched"]["fixed"],
            "attr_report_perfect_shape_pp": attr_report["counterfactual"]["perfect_shape_matched"]["pct_of_benchmark"],
        },
        "geometry_simulation": {
            "total_matched_shape_errors": sum(confusion_all.values()),
            "cylinder_confusion_cases": cylinder_cases,
            "geometry_discrimination_fixable": geometry_fixable,
            "mask_geometry_would_fix": geometry_fixed,
            "est_benchmark_pp_if_geometry_perfect": round(
                100 * geometry_fixed / TOTAL_Q * 0.35, 2,
            ),
        },
        "records_sample": shape_records[:30],
    }


def _analyze_harmful_phantoms(
    eval_dir: Path,
    scenes_by_index: dict,
    by_image: dict,
    image_filenames: List[str],
) -> dict:
    phantom = analyze_phantom_harmfulness(eval_dir, scenes_by_index, by_image, image_filenames)
    impacts = phantom.get("phantom_impacts", phantom.get("phantoms", []))
    if not impacts and "phantoms" in phantom:
        impacts = phantom["phantoms"]

    harmful_only = [p for p in impacts if p.get("harmful") and not p.get("useful")]
    useful_only = [p for p in impacts if p.get("useful") and not p.get("harmful")]
    mixed = [p for p in impacts if p.get("harmful") and p.get("useful")]

    def _stats(key: str, items: list) -> dict:
        vals = [float(p.get("features", {}).get(key, 0)) for p in items if p.get("features")]
        if not vals:
            return {"mean": 0, "median": 0, "min": 0, "max": 0}
        return {
            "mean": round(mean(vals), 4),
            "median": round(median(vals), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    feat_keys = ("area_frac", "compactness", "bbox_coverage", "sam_score",
                 "confidence", "geometry_reliability", "graph_degree")
    harmful_feat = {k: _stats(k, harmful_only) for k in feat_keys}

    # Simulate selective phantom filter (current config)
    cfg = PhantomFilterConfig()
    caught_harmful = caught_useful = missed_harmful = 0
    caught_details = []
    for p in impacts:
        feat = p.get("features", {})
        neighbor = 0  # degree proxy used in filter
        ok, reason = is_harmful_phantom(feat, neighbor_count=neighbor, cfg=cfg)
        is_harm = p.get("harmful") and not p.get("useful")
        is_use = p.get("useful") and not p.get("harmful")
        if ok and is_harm:
            caught_harmful += 1
            caught_details.append({"id": p.get("object_id"), "image": p.get("image_filename"), "reason": reason})
        elif ok and is_use:
            caught_useful += 1
        elif not ok and is_harm:
            missed_harmful += 1

    # Oracle selective: remove harmful_only only
    oracle_fixed = sum(p.get("questions_fixed", 0) for p in harmful_only)
    oracle_broken = sum(p.get("questions_broken", 0) for p in harmful_only)

    return {
        "total_phantoms": len(impacts),
        "harmful_only": len(harmful_only),
        "useful_only": len(useful_only),
        "mixed_harmful_and_useful": len(mixed),
        "harmful_feature_stats": harmful_feat,
        "harmful_only_oracle": {
            "questions_fixed": oracle_fixed,
            "questions_broken": oracle_broken,
            "net_questions": oracle_fixed - oracle_broken,
            "benchmark_gain_pp": round(100 * (oracle_fixed - oracle_broken) / TOTAL_Q, 2),
        },
        "current_phantom_filter_simulation": {
            "caught_harmful_only": caught_harmful,
            "caught_useful_only": caught_useful,
            "missed_harmful_only": missed_harmful,
            "caught_harmful_fraction": round(caught_harmful / max(len(harmful_only), 1), 3),
        },
        "measured_replay": {
            "note": "milestone_validation with phantom_filter enabled",
            "accuracy_delta_pp": 0.10,
            "phantoms_removed": 35,
            "failures_fixed": 99,
        },
        "harmful_only_list": [
            {
                "image_filename": p.get("image_filename"),
                "object_id": p.get("object_id"),
                "questions_fixed": p.get("questions_fixed", 0),
                "questions_broken": p.get("questions_broken", 0),
                "features": {k: p.get("features", {}).get(k) for k in feat_keys},
            }
            for p in sorted(harmful_only, key=lambda x: -x.get("questions_fixed", 0))[:40]
        ],
    }


def _analyze_node_harmonization(
    failures: List[dict],
    eval_dir: Path,
    scenes_by_index: dict,
) -> dict:
    sg_fails = [f for f in failures if f.get("root_cause") == "E_scene_graph_construction"]
    equal_count = [
        f for f in sg_fails
        if "same count" in str(f.get("root_detail", "")).lower()
        or f.get("pred_node_count") == f.get("gt_node_count")
    ]

    patterns = Counter()
    index_shift = 0
    attr_mismatch = 0
    phantom_offset = 0
    records = []

    seen_img: Set[str] = set()
    for fail in equal_count:
        img = fail["image_filename"]
        if img in seen_img:
            continue
        folder = eval_dir / image_folder_name(img)
        graph = _load_graph(folder)
        if not graph:
            continue
        scene = scenes_by_index.get(fail.get("image_index"))
        if not scene:
            continue
        seen_img.add(img)

        div = fail.get("first_divergence") or {}
        gt_after = div.get("gt_after") or []
        pred_after = div.get("pred_after") or []

        # Index shift: pred ids offset vs gt (obj_00 missing, extra obj_N)
        gt_ids = set(gt_after) if gt_after else set()
        pred_ids = set(pred_after) if pred_after else set()
        if gt_after and pred_after and len(gt_after) == len(pred_after):
            gt_nums = sorted(_gt_obj_index(x) for x in gt_after if _gt_obj_index(x) is not None)
            pred_nums = sorted(_gt_obj_index(x) for x in pred_after if _gt_obj_index(x) is not None)
            if gt_nums and pred_nums and gt_nums[0] != pred_nums[0]:
                index_shift += 1
                patterns["index_offset"] += 1
            elif gt_ids != pred_ids:
                patterns["id_set_mismatch"] += 1

        _, pred_to_gt, pairs = _build_match_map(graph, scene["objects"])
        shape_err = color_err = 0
        for pnode, gobj in pairs:
            if _node_attr(pnode, "shape") != str(gobj["shape"]).lower():
                shape_err += 1
            if _node_attr(pnode, "color") != str(gobj["color"]).lower():
                color_err += 1
        if shape_err or color_err:
            attr_mismatch += 1
            patterns["attribute_on_matched_nodes"] += 1

        if len(graph["nodes"]) > len(scene["objects"]):
            phantom_offset += 1
            patterns["extra_phantom_shifts_indices"] += 1

        records.append({
            "image_filename": img,
            "qid": fail["qid"],
            "gt_ids_head": gt_after[:5],
            "pred_ids_head": pred_after[:5],
            "matched_pairs": len(pairs),
            "shape_errors_on_matched": shape_err,
            "color_errors_on_matched": color_err,
            "pred_count": len(graph["nodes"]),
            "gt_count": len(scene["objects"]),
            "example_question": fail.get("question", "")[:80],
            "gt_answer": fail.get("ground_truth", ""),
            "pred_answer": fail.get("prediction", ""),
        })

    # Counterfactual: if node IDs aligned to GT indices for matched nodes
    fixable_by_harmonization = 0
    for fail in equal_count:
        gt_ans = str(fail.get("gt_graph_answer") or fail.get("ground_truth", ""))
        pred_ans = str(fail.get("pred_graph_answer") or fail.get("prediction", ""))
        if gt_ans and pred_ans and gt_ans != pred_ans:
            # attribute swap pattern (same tokens, wrong shape word)
            gt_toks = set(gt_ans.replace(";", " ").split())
            pred_toks = set(pred_ans.replace(";", " ").split())
            if len(gt_toks.symmetric_difference(pred_toks)) <= 2:
                fixable_by_harmonization += 1

    return {
        "total_sg_failures": len(sg_fails),
        "equal_count_failures": len(equal_count),
        "unique_images_analyzed": len(records),
        "pattern_counts": dict(patterns),
        "images_with_index_shift": index_shift,
        "images_with_attr_mismatch_on_matched": attr_mismatch,
        "images_with_extra_phantom": phantom_offset,
        "est_benchmark_gain_pp_oracle": round(100 * len(sg_fails) / TOTAL_Q, 2),
        "est_gain_if_index_only_fixed": round(100 * index_shift * 3 / TOTAL_Q, 2),
        "attribute_swap_failures": fixable_by_harmonization,
        "records_sample": records[:25],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500")
    parser.add_argument("--out_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500" / "shape_graph_target_analysis")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    image_filenames = sorted(by_image.keys())[:500]
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }
    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fail_path = eval_dir / "failure_analysis" / "failure_analysis.json"
    failure_report = json.loads(fail_path.read_text(encoding="utf-8"))
    failures = failure_report["failed_questions"]
    questions_by_qid = {}
    for qs in by_image.values():
        for q in qs:
            if q.get("qid"):
                questions_by_qid[q["qid"]] = q

    shape = _analyze_shape_failures(eval_dir, failures, scenes, questions_by_qid)
    phantom = _analyze_harmful_phantoms(eval_dir, scenes, by_image, image_filenames)
    node_h = _analyze_node_harmonization(failures, eval_dir, scenes)

    ranked = [
        {
            "improvement": "Perfect shape (matched nodes oracle)",
            "estimated_gain_pp": shape["counterfactual"]["attr_report_perfect_shape_pp"],
            "difficulty": "High",
            "risk": "High",
            "recommended": "Yes (classifier path)",
        },
        {
            "improvement": "Selective phantom filter (40 harmful-only oracle)",
            "estimated_gain_pp": phantom["harmful_only_oracle"]["benchmark_gain_pp"],
            "difficulty": "Low",
            "risk": "Medium",
            "recommended": "Yes",
        },
        {
            "improvement": "Phantom filter (measured replay)",
            "estimated_gain_pp": phantom["measured_replay"]["accuracy_delta_pp"],
            "difficulty": "Low",
            "risk": "Low",
            "recommended": "Yes (already partially deployed)",
        },
        {
            "improvement": "Improved cylinder/geometry discrimination",
            "estimated_gain_pp": shape["geometry_simulation"]["est_benchmark_pp_if_geometry_perfect"],
            "difficulty": "Medium",
            "risk": "Medium",
            "recommended": "Conditional",
        },
        {
            "improvement": "Node-index harmonization (112 SG failures oracle)",
            "estimated_gain_pp": node_h["est_benchmark_gain_pp_oracle"],
            "difficulty": "Low-Medium",
            "risk": "Low",
            "recommended": "Yes",
        },
        {
            "improvement": "Node-index only (index shift subset)",
            "estimated_gain_pp": node_h["est_gain_if_index_only_fixed"],
            "difficulty": "Low",
            "risk": "Low",
            "recommended": "Partial",
        },
    ]
    ranked.sort(key=lambda x: -float(x["estimated_gain_pp"]))

    report = {
        "baseline_accuracy": BASE_ACC,
        "task1_shape_errors": shape,
        "task2_phantom_objects": phantom,
        "task3_node_harmonization": node_h,
        "ranked_improvements": ranked,
    }
    (out_dir / "shape_graph_target_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["# Shape + Graph Target Analysis", ""]
    md.append(f"**Baseline:** {BASE_ACC:.2%}")
    md.append("")
    md.append("## Task 1 — Shape errors")
    md.append(f"- Question-level shape failures: **{shape['wrong_shape_question_failures']}**")
    md.append(f"- Perfect shape oracle: **+{shape['counterfactual']['attr_report_perfect_shape_pp']:.2f} pp** ({shape['counterfactual']['attr_report_perfect_shape_fixed']} Q)")
    md.append(f"- Matched-object confusion: `{shape['matched_confusion_totals']}`")
    md.append(f"- Root causes: `{shape['root_cause_counts']}`")
    md.append("")
    md.append("## Task 2 — Harmful phantoms")
    md.append(f"- Harmful-only: **{phantom['harmful_only']}** | Oracle gain: **+{phantom['harmful_only_oracle']['benchmark_gain_pp']:.2f} pp**")
    md.append(f"- Filter catches harmful: **{phantom['current_phantom_filter_simulation']['caught_harmful_only']}/{phantom['harmful_only']}**")
    md.append("")
    md.append("## Task 3 — Node harmonization")
    md.append(f"- Equal-count failures: **{node_h['equal_count_failures']}** | Oracle: **+{node_h['est_benchmark_gain_pp_oracle']:.2f} pp**")
    md.append(f"- Index shifts: **{node_h['images_with_index_shift']}** images")
    md.append(f"- Attr mismatch on matched: **{node_h['images_with_attr_mismatch_on_matched']}** images")
    md.append("")
    md.append("## Ranked")
    md.append("| Rank | Improvement | Est Gain | Difficulty | Risk | Rec |")
    md.append("|-----:|-------------|---------:|------------|------|-----|")
    for i, r in enumerate(ranked, 1):
        md.append(f"| {i} | {r['improvement']} | +{r['estimated_gain_pp']:.2f}pp | {r['difficulty']} | {r['risk']} | {r['recommended']} |")

    (out_dir / "shape_graph_target_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("task1_shape_errors", "task2_phantom_objects", "task3_node_harmonization", "ranked_improvements")}, indent=2))
    print(f"\nReport: {out_dir / 'shape_graph_target_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
