"""Deep analysis of C_attribute_filter failures with counterfactual attribute oracles."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.attribute_eval import _gt_centroids, _match_pairs, _node_attr, _pred_centroids
from graphspar3d.benchmark.analysis.failure_analysis import _first_divergence, _run_answer, _trace_program
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.symgrap.spatial_program import _parse_compound_filter

_MATCH_DIST_PX = 28.0
_ATTR_CAUSE = "C_attribute_filter"

_CATEGORIES = (
    "wrong_color_prediction",
    "wrong_shape_prediction",
    "duplicate_object_contamination",
    "over_detection_incorrect_filter",
    "missing_object",
    "incorrect_referent_selection",
    "other",
)


def _gt_obj_index(node_id: str) -> Optional[int]:
    m = re.match(r"obj_(\d+)", str(node_id))
    return int(m.group(1)) if m else None


def _build_match_map(
    pred_graph: dict,
    gt_objects: List[dict],
) -> Tuple[Dict[int, str], Dict[str, dict], List[Tuple[dict, dict]]]:
    """GT index → pred id, pred id → GT object, pair list."""
    pred_list = _pred_centroids(pred_graph)
    gt_list = _gt_centroids(gt_objects)
    pairs = _match_pairs(pred_list, gt_list, _MATCH_DIST_PX)
    gt_to_pred: Dict[int, str] = {}
    pred_to_gt: Dict[str, dict] = {}
    for pnode, gobj in pairs:
        for i, o in enumerate(gt_objects):
            if o is gobj:
                gt_to_pred[i] = pnode["id"]
                pred_to_gt[pnode["id"]] = gobj
                break
    return gt_to_pred, pred_to_gt, pairs


def _node_by_id(graph: dict) -> Dict[str, dict]:
    return {n["id"]: n for n in graph.get("nodes", [])}


def _rebuild_label(node: dict) -> str:
    size = str(node.get("size", "large")).lower()
    color = str(node.get("color", "unknown")).lower()
    shape = str(node.get("shape", "cube")).lower()
    parts = [p for p in (size, color, shape) if p and p != "unknown"]
    return " ".join(parts) if parts else node.get("label", "object")


def _apply_oracle_colors(
    graph: dict,
    pred_to_gt: Dict[str, dict],
    *,
    neutralize_unmatched: bool = False,
) -> dict:
    g = copy.deepcopy(graph)
    matched_ids = set(pred_to_gt.keys())
    for n in g.get("nodes", []):
        nid = n["id"]
        if nid in pred_to_gt:
            gt = pred_to_gt[nid]
            n["color"] = gt["color"]
            n["color_prediction"] = gt["color"]
        elif neutralize_unmatched:
            n["color"] = "unknown"
            n["color_prediction"] = "unknown"
        n["label"] = _rebuild_label(n)
    return g


def _apply_oracle_shapes(graph: dict, pred_to_gt: Dict[str, dict]) -> dict:
    g = copy.deepcopy(graph)
    for n in g.get("nodes", []):
        if n["id"] in pred_to_gt:
            gt = pred_to_gt[n["id"]]
            n["shape"] = gt["shape"]
            n["classifier_shape"] = gt["shape"]
            n["label"] = _rebuild_label(n)
    return g


def _apply_oracle_color_and_shape(graph: dict, pred_to_gt: Dict[str, dict], **kw) -> dict:
    g = _apply_oracle_colors(graph, pred_to_gt, **kw)
    return _apply_oracle_shapes(g, pred_to_gt)


def _filter_passes(node: dict, filters: dict) -> bool:
    from graphspar3d.core.scene_graph_io import node_matches_filters
    return node_matches_filters(node, filters)


def _object_matches_filter(obj: dict, filters: dict) -> bool:
    for key, val in filters.items():
        if str(obj.get(key, "")).lower() != str(val).lower():
            return False
    return True


def _segmentation_duplicates(
    nodes: List[dict],
    gt_objects: List[dict],
) -> Set[str]:
    """Pred node ids that are extras beyond GT count for (color, shape)."""
    gt_cs = Counter((o["color"], o["shape"]) for o in gt_objects)
    by_label: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for n in nodes:
        by_label[(str(n.get("color", "?")).lower(), str(n.get("shape", "?")).lower())].append(n)
    extras: Set[str] = set()
    for key, group in by_label.items():
        gt_n = gt_cs.get(key, 0)
        if len(group) <= gt_n:
            continue
        sorted_g = sorted(
            group,
            key=lambda n: float(n.get("bbox", [0, 0, 1, 1])[2] - n.get("bbox", [0, 0, 1, 1])[0])
            * float(n.get("bbox", [0, 0, 1, 1])[3] - n.get("bbox", [0, 0, 1, 1])[1]),
        )
        for n in sorted_g[: len(group) - gt_n]:
            extras.add(n["id"])
    return extras


def _classify_failure(
    fail: dict,
    pred_graph: dict,
    gt_objects: List[dict],
    gt_to_pred: Dict[int, str],
    pred_to_gt: Dict[str, dict],
    div: Optional[dict],
) -> Tuple[str, dict]:
    """Return primary category and detail dict."""
    pred_count = len(pred_graph.get("nodes", []))
    gt_count = len(gt_objects)
    matched = len(pred_to_gt)
    idx = _node_by_id(pred_graph)
    nodes = pred_graph.get("nodes", [])
    extras = _segmentation_duplicates(nodes, gt_objects)

    fn = (div or {}).get("function", fail.get("root_detail", ""))
    gt_pool = (div or {}).get("gt_after")
    pred_pool = (div or {}).get("pred_after")

    detail: dict = {
        "pred_node_count": pred_count,
        "gt_node_count": gt_count,
        "matched_objects": matched,
        "segmentation_duplicate_ids": sorted(extras),
        "divergence_function": fn,
        "gt_pool": gt_pool,
        "pred_pool": pred_pool,
    }

    filters: dict = {}
    if isinstance(fn, str) and fn.startswith("filter_"):
        try:
            filters = _parse_compound_filter(fn)
        except ValueError:
            pass
    detail["filters"] = filters

    gt_target_indices = [
        i for i in (_gt_obj_index(x) for x in (gt_pool or []))
        if i is not None and i < len(gt_objects)
    ]
    unmatched_targets = [i for i in gt_target_indices if i not in gt_to_pred]
    if unmatched_targets:
        detail["unmatched_gt_indices"] = unmatched_targets
        detail["reason"] = "filter target GT object(s) not spatially matched"
        return "missing_object", detail

    if isinstance(pred_pool, list) and isinstance(gt_pool, list):
        if len(pred_pool) == 0 and len(gt_pool) > 0:
            for gi in gt_target_indices:
                pid = gt_to_pred.get(gi)
                if not pid:
                    continue
                node = idx[pid]
                gt_obj = gt_objects[gi]
                if filters.get("color") and _node_attr(node, "color") != str(gt_obj["color"]).lower():
                    detail["true_object_ids"] = [pid]
                    detail["reason"] = "filter empty; true object mis-colored"
                    return "wrong_color_prediction", detail
                if filters.get("shape") and _node_attr(node, "shape") != str(gt_obj["shape"]).lower():
                    detail["true_object_ids"] = [pid]
                    detail["reason"] = "filter empty; true object mis-shaped"
                    return "wrong_shape_prediction", detail
            detail["reason"] = "filter returned empty pool"
            return "missing_object", detail

        if len(pred_pool) > len(gt_pool):
            if any(p in extras for p in pred_pool):
                detail["reason"] = "duplicate nodes in filter pool"
                return "duplicate_object_contamination", detail
            if pred_count > gt_count or any(p not in pred_to_gt for p in pred_pool):
                detail["reason"] = f"pred pool {len(pred_pool)} > gt pool {len(gt_pool)}"
                return "over_detection_incorrect_filter", detail
            detail["reason"] = "ambiguous filter pool size"
            return "duplicate_object_contamination", detail

        if len(pred_pool) == 1 and len(gt_pool) == 1:
            pid = pred_pool[0]
            gid = gt_pool[0]
            gt_i = _gt_obj_index(gid)
            expected_pid = gt_to_pred.get(gt_i) if gt_i is not None else None
            detail["pred_selected"] = pid
            detail["gt_expected_node"] = gid
            detail["spatially_expected_pred"] = expected_pid

            if expected_pid == pid and gt_i is not None:
                node = idx.get(pid, {})
                gt_target = gt_objects[gt_i]
                color_ok = _node_attr(node, "color") == str(gt_target.get("color", "")).lower()
                shape_ok = _node_attr(node, "shape") == str(gt_target.get("shape", "")).lower()
                if color_ok and shape_ok and _object_matches_filter(gt_target, filters):
                    detail["reason"] = "filter semantically correct; failure downstream (ID-only trace divergence)"
                    if pred_count > gt_count or extras:
                        return "over_detection_incorrect_filter", detail
                    if matched < gt_count:
                        return "missing_object", detail
                    return "other", detail

            if pid not in pred_to_gt and pid in extras:
                detail["reason"] = "phantom duplicate selected"
                return "duplicate_object_contamination", detail
            if pid not in pred_to_gt:
                detail["reason"] = "unmatched phantom selected by filter"
                return "over_detection_incorrect_filter", detail

            if expected_pid and pid != expected_pid:
                pred_node = idx.get(pid, {})
                exp_node = idx.get(expected_pid, {})
                gt_target = gt_objects[gt_i] if gt_i is not None else {}
                pred_color = _node_attr(pred_node, "color")
                pred_shape = _node_attr(pred_node, "shape")
                exp_color = _node_attr(exp_node, "color")
                exp_shape = _node_attr(exp_node, "shape")
                gt_color = str(gt_target.get("color", "")).lower()
                gt_shape = str(gt_target.get("shape", "")).lower()

                if pid in extras:
                    detail["reason"] = "segmentation duplicate selected instead of true object"
                    return "duplicate_object_contamination", detail

                if exp_color != gt_color:
                    detail["reason"] = f"true object {expected_pid} has wrong color {exp_color}"
                    return "wrong_color_prediction", detail
                if exp_shape != gt_shape:
                    detail["reason"] = f"true object {expected_pid} has wrong shape {exp_shape}"
                    return "wrong_shape_prediction", detail

                gt_match_count = sum(1 for o in gt_objects if _object_matches_filter(o, filters))
                if gt_match_count >= 2 and pred_color == gt_color and pred_shape == gt_shape:
                    detail["reason"] = "multiple GT objects match filter; wrong instance"
                    return "incorrect_referent_selection", detail

                if pred_color != gt_color:
                    detail["reason"] = f"selected {pid} color {pred_color} != target {gt_color}"
                    return "wrong_color_prediction", detail
                if pred_shape != gt_shape:
                    detail["reason"] = f"selected {pid} shape {pred_shape} != target {gt_shape}"
                    return "wrong_shape_prediction", detail

                if pred_count > gt_count:
                    return "over_detection_incorrect_filter", detail
                detail["reason"] = "wrong spatial instance at filter"
                return "incorrect_referent_selection", detail

            if expected_pid == pid:
                node = idx.get(pid, {})
                gt_obj = pred_to_gt.get(pid, {})
                if _node_attr(node, "color") != str(gt_obj.get("color", "")).lower():
                    detail["reason"] = "spatial match has wrong color"
                    return "wrong_color_prediction", detail
                if _node_attr(node, "shape") != str(gt_obj.get("shape", "")).lower():
                    detail["reason"] = "spatial match has wrong shape"
                    return "wrong_shape_prediction", detail

    if pred_count > gt_count and extras:
        detail["reason"] = "scene has segmentation duplicates"
        return "duplicate_object_contamination", detail
    if pred_count > gt_count:
        detail["reason"] = f"pred_count {pred_count} > gt_count {gt_count}"
        return "over_detection_incorrect_filter", detail
    if matched < gt_count:
        detail["reason"] = f"only {matched}/{gt_count} GT objects spatially matched"
        return "missing_object", detail

    color_mismatches = [
        nid for nid, gt in pred_to_gt.items()
        if _node_attr(idx[nid], "color") != str(gt.get("color", "")).lower()
    ]
    shape_mismatches = [
        nid for nid, gt in pred_to_gt.items()
        if _node_attr(idx[nid], "shape") != str(gt.get("shape", "")).lower()
    ]
    detail["color_mismatches"] = color_mismatches
    detail["shape_mismatches"] = shape_mismatches

    if shape_mismatches and not color_mismatches:
        detail["reason"] = "shape errors on matched objects"
        return "wrong_shape_prediction", detail
    if color_mismatches:
        detail["reason"] = "color errors on matched objects"
        return "wrong_color_prediction", detail

    detail["reason"] = "unclassified attribute filter divergence"
    return "other", detail


@dataclass
class AttributeFailureRecord:
    qid: str
    image_filename: str
    question: str
    ground_truth: str
    prediction: str
    category: str
    detail: dict
    fixed_by_perfect_color_matched: bool
    fixed_by_perfect_color_neutralize: bool
    fixed_by_perfect_shape: bool
    fixed_by_perfect_color_and_shape: bool
    color_confusion_pair: Optional[Tuple[str, str]] = None


def analyze_attribute_filter_failures(
    eval_dir: Path,
    failures: List[dict],
    questions_by_qid: Dict[str, dict],
    scenes_by_index: Dict[int, dict],
) -> dict:
    attr_failures = [f for f in failures if f.get("root_cause") == _ATTR_CAUSE]
    records: List[AttributeFailureRecord] = []
    category_counts: Counter = Counter()
    color_pairs: List[Tuple[str, str]] = []
    failure_color_pairs: List[Tuple[str, str]] = []

    perfect_color_matched_fix = 0
    perfect_color_neutral_fix = 0
    perfect_shape_fix = 0
    perfect_both_fix = 0

    for fail in attr_failures:
        qid = fail["qid"]
        q = questions_by_qid.get(qid)
        if not q or not q.get("program"):
            continue

        folder = eval_dir / image_folder_name(fail["image_filename"])
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            continue

        pred_graph = json.loads(sg_path.read_text(encoding="utf-8"))
        scene = scenes_by_index.get(fail.get("image_index", q.get("image_index", -1)))
        if not scene:
            continue
        gt_objects = scene["objects"]
        program = q["program"]
        gt_ans = fail["ground_truth"]

        gt_graph = build_gt_scene_graph(scene, include_occlusion=True)
        gt_trace = _trace_program(gt_graph, program)
        pred_trace = _trace_program(pred_graph, program)
        div = fail.get("first_divergence") or _first_divergence(gt_trace, pred_trace)

        gt_to_pred, pred_to_gt, pairs = _build_match_map(pred_graph, gt_objects)
        category, detail = _classify_failure(
            fail, pred_graph, gt_objects, gt_to_pred, pred_to_gt, div,
        )
        category_counts[category] += 1

        idx = _node_by_id(pred_graph)
        for nid, gt in pred_to_gt.items():
            pc = _node_attr(idx[nid], "color")
            gc = str(gt.get("color", "")).lower()
            if pc != gc:
                color_pairs.append((pc, gc))

        pred_ans = _run_answer(pred_graph, program)
        g_color = _apply_oracle_colors(pred_graph, pred_to_gt, neutralize_unmatched=False)
        g_color_n = _apply_oracle_colors(pred_graph, pred_to_gt, neutralize_unmatched=True)
        g_shape = _apply_oracle_shapes(pred_graph, pred_to_gt)
        g_both = _apply_oracle_color_and_shape(pred_graph, pred_to_gt, neutralize_unmatched=True)

        ans_color = _run_answer(g_color, program)
        ans_color_n = _run_answer(g_color_n, program)
        ans_shape = _run_answer(g_shape, program)
        ans_both = _run_answer(g_both, program)

        fix_c = answers_match(ans_color, gt_ans) and not answers_match(pred_ans, gt_ans)
        fix_cn = answers_match(ans_color_n, gt_ans) and not answers_match(pred_ans, gt_ans)
        fix_s = answers_match(ans_shape, gt_ans) and not answers_match(pred_ans, gt_ans)
        fix_b = answers_match(ans_both, gt_ans) and not answers_match(pred_ans, gt_ans)

        if fix_c:
            perfect_color_matched_fix += 1
        if fix_cn:
            perfect_color_neutral_fix += 1
        if fix_s:
            perfect_shape_fix += 1
        if fix_b:
            perfect_both_fix += 1

        conf_pair = None
        if detail.get("pred_selected") and detail.get("gt_expected_node"):
            pn = idx.get(detail["pred_selected"], {})
            gt_i = _gt_obj_index(detail["gt_expected_node"])
            if gt_i is not None and gt_i < len(gt_objects):
                conf_pair = (
                    _node_attr(pn, "color"),
                    str(gt_objects[gt_i]["color"]).lower(),
                )
        elif detail.get("true_object_ids"):
            pid = detail["true_object_ids"][0]
            pn = idx.get(pid, {})
            gt_obj = pred_to_gt.get(pid, {})
            if gt_obj:
                conf_pair = (
                    _node_attr(pn, "color"),
                    str(gt_obj.get("color", "")).lower(),
                )
        elif detail.get("spatially_expected_pred"):
            pid = detail["spatially_expected_pred"]
            pn = idx.get(pid, {})
            gt_obj = pred_to_gt.get(pid, {})
            if gt_obj:
                conf_pair = (
                    _node_attr(pn, "color"),
                    str(gt_obj.get("color", "")).lower(),
                )

        records.append(AttributeFailureRecord(
            qid=qid,
            image_filename=fail["image_filename"],
            question=fail.get("question", q.get("question", "")),
            ground_truth=gt_ans,
            prediction=fail.get("prediction", ""),
            category=category,
            detail=detail,
            fixed_by_perfect_color_matched=fix_c,
            fixed_by_perfect_color_neutralize=fix_cn,
            fixed_by_perfect_shape=fix_s,
            fixed_by_perfect_color_and_shape=fix_b,
            color_confusion_pair=conf_pair,
        ))
        if conf_pair and conf_pair[0] != conf_pair[1]:
            failure_color_pairs.append(conf_pair)

    total = len(records)
    labels = sorted(set(g for _, g in color_pairs) | set(p for p, _ in color_pairs))
    cm = {g: {p: 0 for p in labels} for g in labels}
    for pred, gt in color_pairs:
        cm.setdefault(gt, {p: 0 for p in labels})
        cm[gt][pred] = cm[gt].get(pred, 0) + 1

    flabels = sorted(set(g for _, g in failure_color_pairs) | set(p for p, _ in failure_color_pairs))
    fcm = {g: {p: 0 for p in flabels} for g in flabels}
    for pred, gt in failure_color_pairs:
        fcm.setdefault(gt, {p: 0 for p in flabels})
        fcm[gt][pred] = fcm[gt].get(pred, 0) + 1

    pct = {
        k: round(100.0 * v / total, 2) if total else 0.0
        for k, v in category_counts.items()
    }

    top100 = sorted(
        records,
        key=lambda r: (
            0 if r.category == "wrong_color_prediction" else 1,
            r.qid,
        ),
    )[:100]

    return {
        "total_failures": total,
        "category_counts": dict(category_counts),
        "category_percentages": pct,
        "counterfactual": {
            "perfect_color_matched_only": {
                "fixed": perfect_color_matched_fix,
                "pct_of_attr_failures": round(100 * perfect_color_matched_fix / max(total, 1), 2),
                "pct_of_benchmark": round(100 * perfect_color_matched_fix / 10000, 3),
                "description": "GT color on spatially matched pred nodes only; extras unchanged",
            },
            "perfect_color_neutralize_extras": {
                "fixed": perfect_color_neutral_fix,
                "pct_of_attr_failures": round(100 * perfect_color_neutral_fix / max(total, 1), 2),
                "pct_of_benchmark": round(100 * perfect_color_neutral_fix / 10000, 3),
                "description": "GT color on matched nodes; unmatched pred nodes set to unknown",
            },
            "perfect_shape_matched": {
                "fixed": perfect_shape_fix,
                "pct_of_attr_failures": round(100 * perfect_shape_fix / max(total, 1), 2),
                "pct_of_benchmark": round(100 * perfect_shape_fix / 10000, 3),
            },
            "perfect_color_and_shape": {
                "fixed": perfect_both_fix,
                "pct_of_attr_failures": round(100 * perfect_both_fix / max(total, 1), 2),
                "pct_of_benchmark": round(100 * perfect_both_fix / 10000, 3),
            },
        },
        "color_confusion_matrix": {
            "labels": labels,
            "matrix": cm,
            "total_mismatched_pairs": len(color_pairs),
            "note": "All spatially matched pred↔GT objects in scenes with attr failures",
        },
        "filter_failure_color_confusion": {
            "labels": flabels,
            "matrix": fcm,
            "total_pairs": len(failure_color_pairs),
            "note": "Filter-target or selected-node color errors only",
        },
        "top_100_examples": [
            {
                "qid": r.qid,
                "image_filename": r.image_filename,
                "category": r.category,
                "question": r.question,
                "ground_truth": r.ground_truth,
                "prediction": r.prediction,
                "detail": r.detail,
                "fixed_by_perfect_color_matched": r.fixed_by_perfect_color_matched,
                "fixed_by_perfect_color_neutralize": r.fixed_by_perfect_color_neutralize,
                "color_confusion": list(r.color_confusion_pair) if r.color_confusion_pair else None,
            }
            for r in top100
        ],
    }


def write_attribute_failure_report_md(report: dict, path: Path) -> None:
    total = report["total_failures"]
    lines = [
        "# Attribute Filter Failure Analysis",
        "",
        f"Total `C_attribute_filter` failures analyzed: **{total}**",
        "",
        "## Classification",
        "",
        "| Category | Count | % |",
        "|----------|------:|--:|",
    ]
    for cat in _CATEGORIES:
        c = report["category_counts"].get(cat, 0)
        p = report["category_percentages"].get(cat, 0)
        lines.append(f"| {cat} | {c} | {p}% |")

    cf = report["counterfactual"]
    lines.extend([
        "",
        "## Counterfactual — Perfect Color Prediction (measured)",
        "",
        f"- Matched nodes only: **{cf['perfect_color_matched_only']['fixed']}** fixed "
        f"({cf['perfect_color_matched_only']['pct_of_attr_failures']}% of attr failures, "
        f"+{cf['perfect_color_matched_only']['pct_of_benchmark']} pp benchmark)",
        f"- + neutralize unmatched extras: **{cf['perfect_color_neutralize_extras']['fixed']}** fixed "
        f"({cf['perfect_color_neutralize_extras']['pct_of_attr_failures']}%)",
        f"- Perfect shape (matched): **{cf['perfect_shape_matched']['fixed']}** fixed",
        f"- Perfect color + shape: **{cf['perfect_color_and_shape']['fixed']}** fixed",
        "",
        "## Color Confusion (all matched objects in failure scenes)",
        "",
        f"Total mismatched pred↔GT color pairs: **{report['color_confusion_matrix']['total_mismatched_pairs']}**",
        "",
        "## Filter-Target Color Confusion",
        "",
        f"Pairs at filter divergence: **{report['filter_failure_color_confusion']['total_pairs']}**",
    ])
    fcm = report.get("filter_failure_color_confusion", {})
    for gt in fcm.get("labels", []):
        row = fcm.get("matrix", {}).get(gt, {})
        for pred, cnt in sorted(row.items(), key=lambda x: -x[1]):
            if cnt > 0 and pred != gt:
                lines.append(f"- GT `{gt}` predicted as `{pred}`: **{cnt}**")
    path.write_text("\n".join(lines), encoding="utf-8")
