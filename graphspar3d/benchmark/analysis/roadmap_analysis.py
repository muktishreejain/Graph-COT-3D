"""Post-filter roadmap analysis: phantoms, under-detection, attributes, graph construction, counterfactuals."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.attribute_eval import _gt_centroids, _match_pairs, _node_attr, _pred_centroids
from graphspar3d.benchmark.analysis.attribute_failure_analysis import (
    _ATTR_CAUSE,
    _apply_oracle_color_and_shape,
    _apply_oracle_shapes,
    _build_match_map,
    _classify_failure,
    analyze_attribute_filter_failures,
)
from graphspar3d.benchmark.analysis.extra_node_analysis import _load_folder_data, classify_extra_node, collect_extra_nodes
from graphspar3d.benchmark.analysis.failure_analysis import _first_divergence, _run_answer, _trace_program
from graphspar3d.benchmark.analysis.full_object_fp_analysis import collect_full_object_fps
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.image_runner import enrich_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.musep.perception.background_filter import extract_background_features

_MATCH_DIST_PX = 28.0

_CODE_LOCATIONS = {
    "sam_proposal_generation": ["models/sam2_amg.py", "pipeline/stage01_masks.py"],
    "sam_mask_scoring": ["models/sam2_amg.py"],
    "nms_filtering": ["models/sam2_amg.py"],
    "geometry_lifting": ["pipeline/stage03_geometry.py", "graph/scene_graph_builder.py"],
    "object_registration": ["utils/object_registry.py", "main.py"],
    "scene_graph_insertion": ["pipeline/stage05_scene_graph.py", "graph/scene_graph_builder.py"],
    "attribute_shape": ["models/attribute_classifier.py", "perception/apply.py"],
    "attribute_color": ["models/color_classifier.py", "graph/scene_graph_builder.py"],
    "spatial_relations": ["graph/scene_graph_builder.py", "core/scene_graph_io.py"],
    "background_filter": ["perception/background_filter.py", "main.py"],
}


def _load_graph(folder: Path) -> Optional[dict]:
    sg = folder / "05_scene_graph" / "scene_graph.json"
    if not sg.is_file():
        sg = folder / "scene_graph.json"
    if not sg.is_file():
        return None
    return json.loads(sg.read_text(encoding="utf-8"))


def _eval_image_folder(eval_dir: Path, image_filename: str) -> Optional[Path]:
    folder = eval_dir / image_folder_name(image_filename)
    if not folder.is_dir():
        return None
    if _load_graph(folder) is None:
        return None
    return folder


def _remove_node(graph: dict, node_id: str) -> dict:
    g = copy.deepcopy(graph)
    g["nodes"] = [n for n in g.get("nodes", []) if n["id"] != node_id]
    g["edges"] = [
        e for e in g.get("edges", [])
        if e.get("source") != node_id and e.get("target") != node_id
    ]
    return g


def _graph_degree(graph: dict, node_id: str) -> int:
    return sum(
        1 for e in graph.get("edges", [])
        if e.get("source") == node_id or e.get("target") == node_id
    )


def _grade_image_questions(
    graph: dict,
    questions: List[dict],
) -> Dict[str, bool]:
    g = enrich_graph(graph, probabilistic=False)
    out: Dict[str, bool] = {}
    for q in questions:
        if not q.get("program"):
            continue
        pred = _run_answer(g, q["program"])
        out[q["qid"]] = answers_match(pred, str(q.get("answer", "")))
    return out


@dataclass
class PhantomImpact:
    image_filename: str
    object_id: str
    category: str
    harmful: bool
    useful: bool
    questions_fixed: int
    questions_broken: int
    net_impact: int
    features: dict


def analyze_phantom_harmfulness(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    by_image: Dict[str, List[dict]],
    image_filenames: List[str],
) -> dict:
    """Phase 1: per-phantom counterfactual removal on post-filter graphs."""
    extras = [e for e in collect_extra_nodes(eval_dir, scenes_by_index, image_filenames, limit=9999)
              if e.category == "full_object_false_positive"]

    impacts: List[PhantomImpact] = []
    removal_curve: List[dict] = []

    for node in extras:
        folder = eval_dir / image_folder_name(node.image_filename)
        data = _load_folder_data(folder)
        if data is None:
            continue
        graph = _load_graph(folder)
        if graph is None:
            continue
        questions = by_image.get(node.image_filename, [])
        if not questions:
            continue

        before = _grade_image_questions(graph, questions)
        after_graph = _remove_node(graph, node.object_id)
        after = _grade_image_questions(after_graph, questions)

        fixed = broken = 0
        for qid in before:
            if qid not in after:
                continue
            if not before[qid] and after[qid]:
                fixed += 1
            elif before[qid] and not after[qid]:
                broken += 1

        net = fixed - broken
        oid = node.object_id
        sg_node = next((n for n in graph.get("nodes", []) if n["id"] == oid), {})
        feat = extract_background_features(
            oid,
            objects_3d=data["objects_3d"],
            masks_by_id=data["masks_by_id"],
            object_masks=data["object_masks"],
            image_area=data["image_area"],
            img_h=data["img_h"],
            img_w=data["img_w"],
        )
        feat.update({
            "sam_score": node.sam_score,
            "confidence": node.confidence,
            "depth_z": node.depth_z,
            "pred_label": node.pred_label,
            "graph_degree": _graph_degree(graph, oid),
            "label_duplicates_gt": node.features.get("label_duplicates_gt", False)
            if hasattr(node, "features") else False,
        })

        impacts.append(PhantomImpact(
            image_filename=node.image_filename,
            object_id=oid,
            category=node.category,
            harmful=net > 0 or (fixed > 0 and broken == 0),
            useful=broken > 0,
            questions_fixed=fixed,
            questions_broken=broken,
            net_impact=net,
            features=feat,
        ))

    harmful = [p for p in impacts if p.harmful and not p.useful]
    useful = [p for p in impacts if p.useful]
    mixed = [p for p in impacts if p.harmful and p.useful]
    neutral = [p for p in impacts if not p.harmful and not p.useful]

    ranked = sorted(impacts, key=lambda p: (-p.net_impact, -p.questions_fixed))
    cumulative_fixed = 0
    cumulative_broken = 0
    total_q = sum(len(by_image.get(p.image_filename, [])) for p in impacts)
    for i, p in enumerate(ranked):
        if p.net_impact <= 0 and p.questions_broken > 0:
            continue
        cumulative_fixed += p.questions_fixed
        cumulative_broken += p.questions_broken
        removal_curve.append({
            "removed_count": i + 1,
            "cumulative_questions_fixed": cumulative_fixed,
            "cumulative_questions_broken": cumulative_broken,
            "net_question_delta": cumulative_fixed - cumulative_broken,
        })

    cluster_counts = Counter()
    for p in impacts:
        if p.useful and not p.harmful:
            cluster_counts["useful_only"] += 1
        elif p.harmful and not p.useful:
            cluster_counts["harmful_only"] += 1
        elif p.harmful and p.useful:
            cluster_counts["mixed"] += 1
        else:
            cluster_counts["neutral"] += 1

    return {
        "total_phantoms": len(impacts),
        "harmful_only": len(harmful),
        "useful_only": len(useful),
        "mixed": len(mixed),
        "neutral": len(neutral),
        "cluster_counts": dict(cluster_counts),
        "total_questions_fixed_if_remove_harmful_only": sum(p.questions_fixed for p in harmful),
        "total_questions_broken_if_remove_useful": sum(p.questions_broken for p in useful),
        "removal_curve": removal_curve[:50],
        "phantoms": [
            {
                "image_filename": p.image_filename,
                "object_id": p.object_id,
                "harmful": p.harmful,
                "useful": p.useful,
                "questions_fixed": p.questions_fixed,
                "questions_broken": p.questions_broken,
                "net_impact": p.net_impact,
                "features": p.features,
                "survival_stage": "sam_proposal_generation",
            }
            for p in ranked
        ],
        "code_locations": {
            "phantom_creation": _CODE_LOCATIONS["sam_proposal_generation"],
            "selective_suppression": ["perception/phantom_filter.py (proposed)", "perception/background_filter.py"],
        },
    }


def analyze_under_detection(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
) -> dict:
    """Phase 2: unmatched GT objects."""
    filename_to_index = {s["image_filename"]: idx for idx, s in scenes_by_index.items()}
    missed: List[dict] = []

    for image_fn in image_filenames:
        folder = _eval_image_folder(eval_dir, image_fn)
        if folder is None:
            continue
        idx = filename_to_index.get(image_fn)
        if idx is None:
            continue
        scene = scenes_by_index[idx]
        gt_objects = scene["objects"]
        graph = _load_graph(folder)
        assert graph is not None
        pred_list = _pred_centroids(graph)
        gt_list = _gt_centroids(gt_objects)
        pairs = _match_pairs(
            [(a, b, c, n) for a, b, c, n in pred_list],
            [(i, x, y, o) for i, x, y, o in gt_list],
            _MATCH_DIST_PX,
        )
        matched_gt = set()
        for _, gobj in pairs:
            for i, o in enumerate(gt_objects):
                if o is gobj:
                    matched_gt.add(i)
                    break

        for i, obj in enumerate(gt_objects):
            if i in matched_gt:
                continue
            px, py, pz = obj["pixel_coords"]
            dists = [
                float(np.hypot(px - pcx, py - pcy))
                for _, pcx, pcy, _ in pred_list
            ]
            nearest_dist = min(dists) if dists else 999.0
            missed.append({
                "image_filename": image_fn,
                "image_index": idx,
                "gt_index": i,
                "label": f"{obj['size']} {obj['color']} {obj['shape']}",
                "size": obj["size"],
                "color": obj["color"],
                "shape": obj["shape"],
                "pixel_coords": obj["pixel_coords"],
                "nearest_pred_dist_px": round(nearest_dist, 2),
                "pred_node_count": len(pred_list),
                "gt_node_count": len(gt_objects),
                "likely_cause": (
                    "no_proposal_near_centroid" if nearest_dist > _MATCH_DIST_PX
                    else "centroid_match_failed"
                ),
            })

    def _hist(key: str) -> dict:
        c = Counter(m[key] for m in missed)
        return dict(c.most_common())

    return {
        "total_missed_gt_objects": len(missed),
        "histograms": {
            "size": _hist("size"),
            "color": _hist("color"),
            "shape": _hist("shape"),
        },
        "nearest_dist_px": {
            "mean": round(float(np.mean([m["nearest_pred_dist_px"] for m in missed])), 2) if missed else 0,
            "p50": round(float(np.percentile([m["nearest_pred_dist_px"] for m in missed], 50)), 2) if missed else 0,
            "p90": round(float(np.percentile([m["nearest_pred_dist_px"] for m in missed], 90)), 2) if missed else 0,
        },
        "likely_cause_counts": dict(Counter(m["likely_cause"] for m in missed)),
        "examples": sorted(missed, key=lambda m: -m["nearest_pred_dist_px"])[:100],
        "code_locations": {
            "sam_proposal": _CODE_LOCATIONS["sam_proposal_generation"],
            "small_object_recovery": ["models/sam2_amg.py", "configs/clevr_spatialocc_10k.yaml"],
        },
    }


def analyze_scene_graph_construction_failures(
    failures: List[dict],
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    questions_by_qid: Dict[str, dict],
) -> dict:
    """Phase 4: E_scene_graph_construction failures."""
    sg_fails = [f for f in failures if f.get("root_cause") == "E_scene_graph_construction"]
    records = []
    subtype = Counter()

    for fail in sg_fails:
        q = questions_by_qid.get(fail["qid"], {})
        folder = _eval_image_folder(eval_dir, fail["image_filename"])
        if folder is None:
            continue
        graph = _load_graph(folder)
        assert graph is not None
        scene = scenes_by_index.get(fail.get("image_index", q.get("image_index", -1)))
        if not scene:
            continue

        pred_n = len(graph.get("nodes", []))
        gt_n = len(scene["objects"])
        detail = fail.get("root_detail", "")
        if pred_n > gt_n:
            sub = "extra_nodes_same_count_mismatch"
        elif pred_n < gt_n:
            sub = "missing_nodes_count_mismatch"
        else:
            sub = "node_set_mismatch_equal_count"
        subtype[sub] += 1

        records.append({
            "qid": fail["qid"],
            "image_filename": fail["image_filename"],
            "category": fail.get("category"),
            "pred_node_count": pred_n,
            "gt_node_count": gt_n,
            "matched_objects": fail.get("matched_objects"),
            "subtype": sub,
            "first_divergence": fail.get("first_divergence"),
            "detail": detail,
        })

    return {
        "total_failures": len(sg_fails),
        "subtype_counts": dict(subtype),
        "est_gain_pp": round(len(sg_fails) / 9980 * 100, 2),
        "failures": records[:100],
        "code_locations": _CODE_LOCATIONS["scene_graph_insertion"] + _CODE_LOCATIONS["spatial_relations"],
    }


def _shape_confusion_on_matched(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
) -> dict:
    matrix: Counter = Counter()
    total = 0
    correct = 0
    filename_to_index = {s["image_filename"]: idx for idx, s in scenes_by_index.items()}
    for image_fn in image_filenames:
        folder = _eval_image_folder(eval_dir, image_fn)
        if folder is None:
            continue
        idx = filename_to_index.get(image_fn)
        if idx is None:
            continue
        scene = scenes_by_index[idx]
        graph = _load_graph(folder)
        assert graph is not None
        _, pred_to_gt, _ = _build_match_map(graph, scene["objects"])
        nodes = {n["id"]: n for n in graph.get("nodes", [])}
        for pid, gt in pred_to_gt.items():
            ps = _node_attr(nodes[pid], "shape")
            gs = str(gt.get("shape", "")).lower()
            total += 1
            if ps == gs:
                correct += 1
            else:
                matrix[(gs, ps)] += 1
    return {
        "matched_objects": total,
        "shape_accuracy": round(correct / max(total, 1), 4),
        "confusion_gt_to_pred": {f"{a}->{b}": c for (a, b), c in matrix.most_common()},
        "top_confusions": [
            {"gt": a, "pred": b, "count": c} for (a, b), c in matrix.most_common(15)
        ],
    }


def compute_counterfactual_roadmap(
    *,
    total_questions: int,
    current_correct: int,
    failure_report: dict,
    phantom_report: dict,
    under_report: dict,
    attr_report: dict,
    sg_report: dict,
) -> dict:
    """Phase 5: oracle projections."""
    base_acc = current_correct / max(total_questions, 1)
    n_fail = total_questions - current_correct

    rc = failure_report.get("root_cause_estimated_gain", {})
    over_gain = rc.get("A_object_over_detection", {}).get("est_accuracy_gain_if_fixed", 0)
    under_gain = rc.get("A_object_under_detection", {}).get("est_accuracy_gain_if_fixed", 0)
    attr_gain = rc.get("C_attribute_filter", {}).get("est_accuracy_gain_if_fixed", 0)
    sg_gain = rc.get("E_scene_graph_construction", {}).get("est_accuracy_gain_if_fixed", 0)

    perfect_shape = attr_report.get("counterfactual", {}).get("perfect_shape_matched", {})
    perfect_color = attr_report.get("counterfactual", {}).get("perfect_color_matched_only", {})
    perfect_both = attr_report.get("counterfactual", {}).get("perfect_color_and_shape", {})

    harmful_only = phantom_report.get("harmful_only", 0)
    useful_only = phantom_report.get("useful_only", 0)
    selective_phantom_fix = phantom_report.get("total_questions_fixed_if_remove_harmful_only", 0)

    fixes = [
        {
            "fix": "background_filter",
            "status": "completed",
            "measured_gain_pp": 8.42,
            "evidence": "80.68% -> 89.10%",
        },
        {
            "fix": "selective_phantom_removal",
            "status": "projected",
            "oracle_gain_pp": round(selective_phantom_fix / max(total_questions, 1) * 100, 2),
            "harmful_phantoms": harmful_only,
            "useful_phantoms": useful_only,
            "evidence": f"Per-phantom counterfactual: {selective_phantom_fix} questions fixed, blind removal hurts",
        },
        {
            "fix": "over_detection_oracle",
            "status": "upper_bound",
            "oracle_gain_pp": round(over_gain * 100, 2),
            "failures": rc.get("A_object_over_detection", {}).get("failures", 0),
        },
        {
            "fix": "under_detection_oracle",
            "status": "upper_bound",
            "oracle_gain_pp": round(under_gain * 100, 2),
            "missed_gt_objects": under_report.get("total_missed_gt_objects", 0),
        },
        {
            "fix": "perfect_shape",
            "status": "measured_counterfactual",
            "oracle_gain_pp": round(perfect_shape.get("pct_of_benchmark", 0), 2),
            "fixed_count": perfect_shape.get("fixed", 0),
        },
        {
            "fix": "perfect_color",
            "status": "measured_counterfactual",
            "oracle_gain_pp": round(perfect_color.get("pct_of_benchmark", 0), 2),
            "fixed_count": perfect_color.get("fixed", 0),
        },
        {
            "fix": "perfect_shape_and_color",
            "status": "measured_counterfactual",
            "oracle_gain_pp": round(perfect_both.get("pct_of_benchmark", 0), 2),
            "fixed_count": perfect_both.get("fixed", 0),
        },
        {
            "fix": "scene_graph_construction",
            "status": "upper_bound",
            "oracle_gain_pp": round(sg_gain * 100, 2),
            "failures": sg_report.get("total_failures", 0),
        },
    ]

    # Simplified combined projection (non-additive, greedy)
    acc = base_acc
    milestones = {"current": round(acc * 100, 2)}
    for name, delta in [
        ("after_selective_phantoms", selective_phantom_fix / max(total_questions, 1)),
        ("after_under_det_recovery", under_gain * 0.6),
        ("after_shape_fix", perfect_shape.get("pct_of_benchmark", 0) / 100),
        ("after_graph_construction", sg_gain * 0.8),
    ]:
        acc = min(0.99, acc + delta)
        milestones[name] = round(acc * 100, 2)

    ranking = sorted(
        [
            {"fix": f["fix"], "gain_pp": f.get("oracle_gain_pp", f.get("measured_gain_pp", 0)), **f}
            for f in fixes if f.get("status") != "completed"
        ],
        key=lambda x: -x["gain_pp"],
    )

    return {
        "current_accuracy": round(base_acc, 4),
        "fixes": fixes,
        "roi_ranking": ranking,
        "milestones": milestones,
        "combined_note": "Milestones are conservative greedy sums, not independent oracles.",
    }


def run_full_roadmap_analysis(
    eval_dir: Path,
    failure_report: dict,
    scenes_by_index: Dict[int, dict],
    by_image: Dict[str, List[dict]],
    questions_by_qid: Dict[str, dict],
    image_filenames: List[str],
) -> dict:
    failures = failure_report.get("failed_questions", [])

    available_images = [
        fn for fn in image_filenames
        if _eval_image_folder(eval_dir, fn) is not None
    ]

    phantom = analyze_phantom_harmfulness(eval_dir, scenes_by_index, by_image, available_images)
    under = analyze_under_detection(eval_dir, scenes_by_index, available_images)
    shape_cm = _shape_confusion_on_matched(eval_dir, scenes_by_index, available_images)

    attr = analyze_attribute_filter_failures(
        eval_dir, failures, questions_by_qid, scenes_by_index,
    )
    sg = analyze_scene_graph_construction_failures(
        failures, eval_dir, scenes_by_index, questions_by_qid,
    )

    summary = failure_report.get("summary", {})
    counterfactual = compute_counterfactual_roadmap(
        total_questions=summary.get("total_questions", 9980),
        current_correct=summary.get("total_correct", 0),
        failure_report=failure_report,
        phantom_report=phantom,
        under_report=under,
        attr_report=attr,
        sg_report=sg,
    )

    bottleneck = sorted(
        failure_report.get("root_cause_estimated_gain", {}).items(),
        key=lambda x: -x[1].get("failures", 0),
    )

    top100 = failure_report.get("top_100_failure_patterns", [])[:100]

    return {
        "eval_dir": str(eval_dir),
        "current_accuracy": summary.get("overall_accuracy"),
        "phase1_phantom_analysis": phantom,
        "phase2_under_detection": under,
        "phase3_attribute_analysis": {
            **attr,
            "shape_confusion_matched": shape_cm,
        },
        "phase4_scene_graph_construction": sg,
        "phase5_counterfactual_roadmap": counterfactual,
        "updated_bottleneck_ranking": [
            {"rank": i + 1, "root_cause": k, **v}
            for i, (k, v) in enumerate(bottleneck)
        ],
        "top_100_failure_patterns": top100,
        "code_files_responsible": _CODE_LOCATIONS,
    }
