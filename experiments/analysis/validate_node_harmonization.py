#!/usr/bin/env python3
"""Validate node-index harmonization on equal-count scene-graph failures."""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.analysis.attribute_failure_analysis import _build_match_map
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.failure_analysis import _first_divergence, _run_answer, _trace_program
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.analysis.roadmap_analysis import _load_graph
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.psg3d.graph.node_identity import (
    NodeOrderStrategy,
    apply_node_harmonization,
    expected_node_ids,
    needs_contiguous_renumber,
    renumber_nodes,
)

TOTAL_Q = 9980
STRATEGIES: List[NodeOrderStrategy] = ["cy_cx", "cx_cy", "depth_x", "stable_id"]


def _gt_obj_index(node_id: str) -> Optional[int]:
    m = re.match(r"obj_(\d+)", str(node_id))
    return int(m.group(1)) if m else None


def _scene_id_set(graph: dict) -> List[str]:
    return sorted(n["id"] for n in graph.get("nodes", []))


def _index_alignment_score(graph: dict, gt_objects: list) -> Tuple[int, int, List[Tuple[str, int, int]]]:
    """Count pred obj_i aligned with GT obj_i via Hungarian match."""
    _, pred_to_gt, pairs = _build_match_map(graph, gt_objects)
    aligned = 0
    details: List[Tuple[str, int, int]] = []
    for pnode, gobj in pairs:
        pid = pnode["id"]
        gt_idx = next((i for i, o in enumerate(gt_objects) if o is gobj), -1)
        pred_idx = _gt_obj_index(pid)
        if pred_idx is None or gt_idx < 0:
            continue
        details.append((pid, pred_idx, gt_idx))
        if pred_idx == gt_idx:
            aligned += 1
    return aligned, len(pairs), details


def _collect_sg_failure_images(failures: List[dict]) -> List[str]:
    seen: Set[str] = set()
    images: List[str] = []
    for fail in failures:
        if fail.get("root_cause") != "E_scene_graph_construction":
            continue
        img = fail["image_filename"]
        if img in seen:
            continue
        seen.add(img)
        images.append(img)
    return sorted(images)


def _grade_questions(
    graph: dict,
    questions: List[dict],
    *,
    qid_filter: Optional[Set[str]] = None,
) -> Dict[str, int]:
    counts = {"correct": 0, "total": 0}
    for q in questions:
        qid = q.get("qid")
        if qid_filter is not None and qid not in qid_filter:
            continue
        if not q.get("program"):
            continue
        pred = _run_answer(graph, q["program"])
        ok = answers_match(pred, str(q.get("answer", "")))
        counts["total"] += 1
        if ok:
            counts["correct"] += 1
    return counts


def _per_image_report(
    image_fn: str,
    folder: Path,
    scene: dict,
    questions: List[dict],
    sg_qids: Set[str],
) -> dict:
    raw = _load_graph(folder)
    if not raw:
        return {"image_filename": image_fn, "error": "no_graph"}

    gt_graph = build_gt_scene_graph(scene)
    gt_ids = _scene_id_set(gt_graph)
    pred_ids_before = _scene_id_set(raw)
    needs = needs_contiguous_renumber(raw)

    div_before = None
    for q in questions:
        if q.get("qid") not in sg_qids:
            continue
        div_before = _first_divergence(
            _trace_program(gt_graph, q["program"]),
            _trace_program(raw, q["program"]),
        )
        break

    strategy_scores = {}
    best_strategy: Optional[NodeOrderStrategy] = None
    best_align = -1
    for strategy in STRATEGIES:
        g = copy.deepcopy(raw)
        g, _ = renumber_nodes(g, strategy=strategy)
        aligned, n_pairs, pairs = _index_alignment_score(g, scene["objects"])
        pred_ids = _scene_id_set(g)
        scene_ok = pred_ids == gt_ids
        strategy_scores[strategy] = {
            "index_aligned": aligned,
            "matched_pairs": n_pairs,
            "scene_id_set_match": scene_ok,
            "pred_ids_head": pred_ids[:5],
            "pair_sample": [(p, pi, gi) for p, pi, gi in pairs[:5]],
        }
        if aligned > best_align:
            best_align = aligned
            best_strategy = strategy

    harmonized = apply_node_harmonization(copy.deepcopy(raw))
    pred_ids_after = _scene_id_set(harmonized)
    aligned_after, _, pair_after = _index_alignment_score(harmonized, scene["objects"])

    fixed = broken = still_wrong = 0
    for q in questions:
        qid = q.get("qid")
        if qid not in sg_qids:
            continue
        gt_ans = str(q.get("answer", ""))
        before_ans = _run_answer(raw, q["program"])
        after_ans = _run_answer(harmonized, q["program"])
        was_ok = answers_match(before_ans, gt_ans)
        now_ok = answers_match(after_ans, gt_ans)
        if not was_ok and now_ok:
            fixed += 1
        elif was_ok and not now_ok:
            broken += 1
        elif not now_ok:
            still_wrong += 1

    return {
        "image_filename": image_fn,
        "gt_count": len(scene["objects"]),
        "pred_count": len(raw.get("nodes", [])),
        "needs_renumber": needs,
        "gt_ids_head": gt_ids[:5],
        "pred_ids_before": pred_ids_before[:8],
        "pred_ids_after": pred_ids_after[:8],
        "first_divergence_before": div_before,
        "index_aligned_after_default": aligned_after,
        "pair_sample_after": [(p, pi, gi) for p, pi, gi in pair_after[:7]],
        "best_strategy_by_index_align": best_strategy,
        "strategy_scores": strategy_scores,
        "sg_questions_fixed": fixed,
        "sg_questions_broken": broken,
        "sg_questions_still_wrong": still_wrong,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500")
    parser.add_argument("--out_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500" / "node_harmonization_validation")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--full_n500", action="store_true", help="Also grade all n500 questions for regression")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }

    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fail_path = eval_dir / "failure_analysis" / "failure_analysis.json"
    failures = json.loads(fail_path.read_text(encoding="utf-8"))["failed_questions"]
    sg_failures = [f for f in failures if f.get("root_cause") == "E_scene_graph_construction"]
    sg_qids = {f["qid"] for f in sg_failures if f.get("qid")}
    failure_images = _collect_sg_failure_images(failures)

    per_image = []
    for img in failure_images:
        folder = eval_dir / image_folder_name(img)
        q0 = (by_image.get(img) or [{}])[0]
        scene = scenes.get(q0.get("image_index"))
        if not scene:
            continue
        per_image.append(_per_image_report(img, folder, scene, by_image.get(img, []), sg_qids))

    # Strategy aggregate on failure images
    strategy_totals = {s: {"aligned": 0, "pairs": 0, "scene_ok": 0} for s in STRATEGIES}
    for rec in per_image:
        for s, sc in rec.get("strategy_scores", {}).items():
            strategy_totals[s]["aligned"] += sc["index_aligned"]
            strategy_totals[s]["pairs"] += sc["matched_pairs"]
            strategy_totals[s]["scene_ok"] += int(sc["scene_id_set_match"])

    before_scene_mismatch = sum(
        1 for r in per_image
        if r.get("first_divergence_before", {}) and r["first_divergence_before"].get("function") == "scene"
    )
    after_scene_mismatch = sum(
        1 for r in per_image if r.get("pred_ids_after") != r.get("gt_ids_head")  # head check insufficient
    )
    # proper after: all should match full expected set
    after_scene_ok = sum(
        1 for r in per_image
        if r.get("pred_ids_after") and r["pred_ids_after"] == [f"obj_{i:02d}" for i in range(r["gt_count"])]
    )

    total_fixed = sum(r.get("sg_questions_fixed", 0) for r in per_image)
    total_broken = sum(r.get("sg_questions_broken", 0) for r in per_image)
    total_still = sum(r.get("sg_questions_still_wrong", 0) for r in per_image)

    # Trace-level scene-step mismatch (failure taxonomy metric)
    trace_scene_before = trace_scene_after = 0
    for fail in sg_failures:
        fn, qid = fail["image_filename"], fail["qid"]
        q = next((x for x in by_image.get(fn, []) if x.get("qid") == qid), None)
        if not q:
            continue
        scene = scenes.get(q["image_index"])
        if not scene:
            continue
        raw = _load_graph(eval_dir / image_folder_name(fn))
        if not raw:
            continue
        harm = apply_node_harmonization(copy.deepcopy(raw))
        gt_g = build_gt_scene_graph(scene)
        div_b = _first_divergence(_trace_program(gt_g, q["program"]), _trace_program(raw, q["program"]))
        div_a = _first_divergence(_trace_program(gt_g, q["program"]), _trace_program(harm, q["program"]))
        if div_b and div_b.get("function") == "scene":
            trace_scene_before += 1
        if div_a and div_a.get("function") == "scene":
            trace_scene_after += 1

    n500_report = None
    if args.full_n500:
        images = sorted(by_image.keys())[:500]
        before_c = after_c = 0
        before_t = after_t = 0
        for fn in images:
            folder = eval_dir / image_folder_name(fn)
            raw = _load_graph(folder)
            if not raw:
                continue
            harm = apply_node_harmonization(copy.deepcopy(raw))
            qs = by_image.get(fn, [])
            b = _grade_questions(raw, qs)
            a = _grade_questions(harm, qs)
            before_c += b["correct"]
            after_c += a["correct"]
            before_t += b["total"]
            after_t += a["total"]
        n500_report = {
            "questions_graded": after_t,
            "accuracy_before": round(before_c / max(before_t, 1), 4),
            "accuracy_after": round(after_c / max(after_t, 1), 4),
            "accuracy_delta_pp": round(100 * (after_c - before_c) / max(after_t, 1), 3),
            "questions_fixed_net": after_c - before_c,
        }

    report = {
        "baseline_accuracy": 0.891,
        "node_set_mismatch_equal_count_before": len(sg_failures),
        "node_set_mismatch_scene_trace_before": trace_scene_before,
        "node_set_mismatch_scene_trace_after": trace_scene_after,
        "scene_trace_failures_eliminated": trace_scene_before - trace_scene_after,
        "unique_failure_images": len(failure_images),
        "images_needing_renumber": sum(1 for r in per_image if r.get("needs_renumber")),
        "scene_step_mismatch_images_before": before_scene_mismatch,
        "scene_id_contiguous_after": after_scene_ok,
        "sg_questions_fixed": total_fixed,
        "sg_questions_broken": total_broken,
        "sg_questions_still_wrong": total_still,
        "est_benchmark_gain_pp": round(100 * total_fixed / TOTAL_Q, 3),
        "strategy_comparison": {
            s: {
                "total_index_aligned": strategy_totals[s]["aligned"],
                "total_matched_pairs": strategy_totals[s]["pairs"],
                "images_scene_id_set_match": strategy_totals[s]["scene_ok"],
                "mean_index_align": round(
                    strategy_totals[s]["aligned"] / max(strategy_totals[s]["pairs"], 1), 4,
                ),
            }
            for s in STRATEGIES
        },
        "per_image": per_image,
        "n500_regression": n500_report,
        "root_cause": (
            "Background/phantom filtering removes early SAM masks (typically obj_00) but "
            "downstream stages keep non-contiguous ids (obj_01..obj_N). GT graphs use "
            "contiguous obj_00..obj_{n-1} from CLEVR scene JSON order. Executor scene "
            "step compares sorted node-id sets and fails when obj_00 is missing."
        ),
    }

    out_path = out_dir / "node_harmonization_validation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Node Harmonization Validation",
        "",
        f"- SG failures before: **{len(sg_failures)}**",
        f"- Unique images: **{len(failure_images)}**",
        f"- Questions fixed (SG subset): **{total_fixed}** (broken: {total_broken})",
        f"- Est. benchmark gain: **+{report['est_benchmark_gain_pp']:.3f} pp**",
        "",
        "## Strategy comparison (index alignment with GT)",
        "| Strategy | Mean index align | Scene ID set match |",
        "|----------|-----------------:|-------------------:|",
    ]
    for s in STRATEGIES:
        sc = report["strategy_comparison"][s]
        md.append(f"| {s} | {sc['mean_index_align']:.3f} | {sc['images_scene_id_set_match']}/{len(per_image)} |")
    (out_dir / "node_harmonization_validation.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps({k: report[k] for k in report if k != "per_image"}, indent=2))
    print(f"\nReport: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
