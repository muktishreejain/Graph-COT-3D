"""Phase-structured eval artifacts and final_result.json."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from graphspar3d.pipeline_io.output_manager import OutputManager, StageDir

logger = logging.getLogger(__name__)

_EVAL_STAGE_DIRS = (
    StageDir.MASKS,
    StageDir.ATTRIBUTES,
    StageDir.GEOMETRY,
    StageDir.OBJECT_REGISTRY,
    StageDir.SCENE_GRAPH,
    StageDir.REASONING,
    StageDir.COUNTERFACTUAL,
    StageDir.GRAPH_COT,
)


def copy_all_phase_artifacts(run_dir: Path, image_dir: Path) -> None:
    """Copy Phases 01-08 stage folders into per-image eval directory."""
    run_dir = Path(run_dir)
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    mgr = OutputManager.open_run(run_dir)

    for stage in _EVAL_STAGE_DIRS:
        src = mgr.stage(stage)
        if not src.is_dir():
            continue
        dst = image_dir / stage.value
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, dirs_exist_ok=True)

    answer_dir = image_dir / "09_answer"
    answer_dir.mkdir(parents=True, exist_ok=True)
    for flat_name in ("predictions.json", "reasoning_trace.json", "scene_graph.json"):
        flat_src = image_dir / flat_name
        if flat_src.is_file():
            shutil.copy2(flat_src, answer_dir / flat_name)


def write_final_result(
    output_dir: Path,
    summary: dict,
    *,
    node_recall: Optional[dict] = None,
    ceiling: Optional[dict] = None,
    attr_eval: Optional[dict] = None,
) -> Path:
    """Write top-level final_result.json and return its path."""
    payload = {
        "total_questions": summary.get("num_questions", 0),
        "total_graded": summary.get("num_graded", 0),
        "total_correct": summary.get("correct", 0),
        "overall_accuracy_all": summary.get("accuracy"),
        "spatial_num_graded": summary.get("spatial_num_graded"),
        "spatial_correct": summary.get("spatial_correct"),
        "spatial_accuracy": summary.get("spatial_accuracy"),
        "occlusion_num_graded": summary.get("occlusion_num_graded"),
        "occlusion_correct": summary.get("occlusion_correct"),
        "occlusion_accuracy": summary.get("occlusion_accuracy"),
        "counterfactual_num_graded": summary.get("counterfactual_num_graded"),
        "counterfactual_correct": summary.get("counterfactual_correct"),
        "counterfactual_accuracy": summary.get("counterfactual_accuracy"),
        "accuracy_by_type": summary.get("accuracy_by_type", {}),
        "num_images": summary.get("num_images", 0),
        "node_recall": node_recall,
        "spatial_ceiling": ceiling,
    }
    if attr_eval:
        for key in (
            "attribute_accuracy",
            "shape_accuracy",
            "color_accuracy",
            "size_accuracy",
        ):
            if attr_eval.get(key) is not None:
                payload[key] = attr_eval[key]
        payload["attribute_eval"] = {
            k: attr_eval.get(k)
            for k in (
                "num_images",
                "matched_object_pairs",
                "unsupported_counts",
            )
        }
    path = Path(output_dir) / "final_result.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def print_final_block(
    summary: dict,
    *,
    node_recall: Optional[dict] = None,
    ceiling: Optional[dict] = None,
) -> None:
    """Print human-readable final result block to console."""
    spatial_graded = summary.get("spatial_num_graded") or 0
    spatial_correct = summary.get("spatial_correct") or 0
    spatial_acc = summary.get("spatial_accuracy")

    print("\n" + "=" * 60)
    print("FINAL RESULT (spatial headline)")
    print("=" * 60)
    print(f"Total questions: {summary.get('num_questions', 0)}")
    if spatial_acc is not None:
        pct = spatial_acc * 100
        print(f"Correct: {spatial_correct} / Total: {spatial_graded} = {pct:.2f}%")
    print("\nAccuracy by type (spatial):")
    for cat in ("spatial_single_hop", "spatial_count", "spatial_list", "spatial_multi_hop"):
        acc = summary.get("accuracy_by_type", {}).get(cat)
        if acc is not None:
            print(f"  {cat}: {acc * 100:.2f}%")
    occ_graded = summary.get("occlusion_num_graded") or 0
    if occ_graded:
        occ_correct = summary.get("occlusion_correct") or 0
        occ_acc = (summary.get("occlusion_accuracy") or 0) * 100
        print("\nOcclusion:")
        print(f"  Correct: {occ_correct} / Total: {occ_graded} = {occ_acc:.2f}%")
    cf_graded = summary.get("counterfactual_num_graded") or 0
    if cf_graded:
        cf_correct = summary.get("counterfactual_correct") or 0
        cf_acc = (summary.get("counterfactual_accuracy") or 0) * 100
        print("\nCounterfactual visibility:")
        print(f"  Correct: {cf_correct} / Total: {cf_graded} = {cf_acc:.2f}%")
    if node_recall:
        print("\nNode recall (perception health):")
        print(f"  mean |pred - GT|: {node_recall.get('mean_abs_error', 'n/a')}")
        print(f"  over-detection rate: {node_recall.get('over_detection_rate', 'n/a')}")
        print(f"  under-detection rate: {node_recall.get('under_detection_rate', 'n/a')}")
    if ceiling:
        print("\nSpatial ceiling (gold graph on predicted vs GT geometry):")
        print(f"  GT-graph accuracy: {ceiling.get('gt_graph_accuracy', 'n/a')}")
        print(f"  Predicted-graph accuracy: {ceiling.get('predicted_graph_accuracy', 'n/a')}")
        print(f"  Pipeline reported accuracy: {ceiling.get('pipeline_reported_accuracy', 'n/a')}")
    print("=" * 60)


def print_attribute_block(attr_eval: Optional[dict]) -> None:
    if not attr_eval:
        return
    print("\nAttribute accuracy (Hungarian match on centroids):")
    for key in ("shape_accuracy", "color_accuracy", "size_accuracy", "attribute_accuracy"):
        val = attr_eval.get(key)
        if val is not None:
            print(f"  {key}: {val * 100:.2f}%")
    unsupported = attr_eval.get("unsupported_counts") or {}
    if any(unsupported.values()):
        print(f"  unsupported_counts: {unsupported}")
