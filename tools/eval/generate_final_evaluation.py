#!/usr/bin/env python3
"""Aggregate final evaluation bundle under outputs/final_evaluation/."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir


def _read_json(path: Path) -> Optional[dict]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def build_final_report(
    eval_dir: Path,
    baseline_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    final_result = _read_json(eval_dir / "final_result.json") or {}
    clevr_raw = _read_json(eval_dir / "clevr_results.json")
    if isinstance(clevr_raw, dict):
        summary = clevr_raw.get("summary", clevr_raw)
    else:
        summary = final_result
    node_recall = _read_json(eval_dir / "node_recall_report.json") or _read_json(eval_dir / "node_recall.json") or {}
    attr_eval = _read_json(eval_dir / "attribute_eval.json") or {}
    ceiling = _read_json(eval_dir / "spatial_ceiling.json") or final_result.get("spatial_ceiling") or {}
    agg = node_recall.get("aggregate", node_recall)

    spatial_acc = (
        summary.get("spatial_accuracy")
        or summary.get("accuracy")
        or final_result.get("spatial_accuracy")
    )
    gt_ceiling = (
        ceiling.get("gt_graph_ceiling")
        or ceiling.get("gt_graph_accuracy")
        or (final_result.get("spatial_ceiling") or {}).get("gt_graph_accuracy")
    )
    pred_graph = ceiling.get("predicted_graph_accuracy") or (final_result.get("spatial_ceiling") or {}).get("predicted_graph_accuracy")
    perception_gap = ceiling.get("perception_gap") or (final_result.get("spatial_ceiling") or {}).get("perception_gap")
    if perception_gap is None and spatial_acc is not None and gt_ceiling is not None:
        perception_gap = round(float(gt_ceiling) - float(spatial_acc), 4)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_dir": str(eval_dir),
        "object_recall": agg.get("object_recall"),
        "object_precision": agg.get("object_precision"),
        "duplicate_rate": agg.get("duplicate_rate"),
        "over_detection_rate": agg.get("over_detection_rate"),
        "under_detection_rate": agg.get("under_detection_rate"),
        "attribute_accuracy": attr_eval.get("attribute_accuracy") or summary.get("attribute_accuracy"),
        "shape_accuracy": attr_eval.get("shape_accuracy") or summary.get("shape_accuracy"),
        "color_accuracy": attr_eval.get("color_accuracy") or summary.get("color_accuracy"),
        "size_accuracy": attr_eval.get("size_accuracy") or summary.get("size_accuracy"),
        "spatial_accuracy": spatial_acc,
        "gt_graph_ceiling": gt_ceiling,
        "predicted_graph_accuracy": pred_graph,
        "perception_gap": perception_gap,
        "occlusion_accuracy": summary.get("occlusion_accuracy"),
        "counterfactual_accuracy": summary.get("counterfactual_accuracy"),
        "calibration": summary.get("calibration_metrics") or summary.get("ece"),
    }

    if baseline_dir and baseline_dir.is_dir():
        base_nr = _read_json(baseline_dir / "node_recall_report.json") or {}
        base_final = _read_json(baseline_dir / "final_result.json") or {}
        base_sum = base_final
        report["before_after"] = {
            "baseline_eval_dir": str(baseline_dir),
            "spatial_accuracy": {
                "before": base_sum.get("spatial_accuracy") or base_sum.get("accuracy"),
                "after": spatial_acc,
            },
            "object_recall": {
                "before": (base_nr.get("aggregate") or base_nr).get("object_recall"),
                "after": agg.get("object_recall"),
            },
            "duplicate_rate": {
                "before": (base_nr.get("aggregate") or base_nr).get("duplicate_rate"),
                "after": agg.get("duplicate_rate"),
            },
        }
    return report


def write_markdown(report: dict, out_path: Path) -> None:
    lines = [
        "# Final Evaluation Report",
        "",
        f"Generated: {report.get('generated_at', '')}",
        "",
        "## Perception",
        f"- Object Recall: **{report.get('object_recall')}**",
        f"- Object Precision: **{report.get('object_precision')}**",
        f"- Duplicate Rate: **{report.get('duplicate_rate')}**",
        f"- Over-detection Rate: **{report.get('over_detection_rate')}**",
        f"- Under-detection Rate: **{report.get('under_detection_rate')}**",
        "",
        "## Attributes",
        f"- Attribute Accuracy: **{report.get('attribute_accuracy')}**",
        f"- Shape: **{report.get('shape_accuracy')}**",
        f"- Color: **{report.get('color_accuracy')}**",
        f"- Size: **{report.get('size_accuracy')}**",
        "",
        "## Spatial Reasoning",
        f"- Spatial Accuracy: **{report.get('spatial_accuracy')}**",
        f"- GT Graph Ceiling: **{report.get('gt_graph_ceiling')}**",
        f"- Predicted Graph Accuracy: **{report.get('predicted_graph_accuracy')}**",
        f"- Perception Gap: **{report.get('perception_gap')}**",
        "",
        "## Experimental",
        f"- Occlusion Accuracy: **{report.get('occlusion_accuracy')}**",
        f"- Counterfactual Accuracy: **{report.get('counterfactual_accuracy')}**",
        f"- Calibration: **{report.get('calibration')}**",
    ]
    ba = report.get("before_after")
    if ba:
        lines.extend(["", "## Before / After", "```json", json.dumps(ba, indent=2), "```"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build outputs/final_evaluation bundle")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="densefix2")
    parser.add_argument("--baseline_tag", default="densefix")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = (args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)).resolve()
    baseline_dir = resolve_eval_output_dir(cfg, args.dataset, args.split, args.baseline_tag)
    out_root = args.output_dir or (PROJECT_ROOT / "outputs" / "final_evaluation")
    out_root.mkdir(parents=True, exist_ok=True)

    copies = {
        "attribute_eval.json": eval_dir / "attribute_eval.json",
        "node_recall_report.json": eval_dir / "node_recall_report.json",
        "clevr_results.json": eval_dir / "clevr_results.json",
        "spatial_ceiling.json": eval_dir / "spatial_ceiling.json",
        "final_result.json": eval_dir / "final_result.json",
    }
    copied = []
    for name, src in copies.items():
        if _copy_if_exists(src, out_root / name):
            copied.append(name)
        elif name == "node_recall_report.json":
            _copy_if_exists(eval_dir / "node_recall.json", out_root / name)

    report = build_final_report(eval_dir, baseline_dir if baseline_dir.is_dir() else None)
    (out_root / "perception_breakdown.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    graph_acc = _read_json(eval_dir / "spatial_ceiling.json")
    if graph_acc:
        (out_root / "graph_accuracy.json").write_text(json.dumps(graph_acc, indent=2), encoding="utf-8")
    write_markdown(report, out_root / "final_report.md")

    manifest = {
        "eval_dir": str(eval_dir),
        "baseline_dir": str(baseline_dir),
        "copied_files": copied,
        "output_tree": sorted(str(p.relative_to(out_root)) for p in out_root.rglob("*") if p.is_file()),
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Final evaluation bundle: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
