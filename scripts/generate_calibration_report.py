#!/usr/bin/env python3
"""
JOURNAL EXTENSION — confidence calibration report for a completed
evaluation directory (heuristic or OrdSpaR backend, CLEVR or CoGenT).

Computes ECE / Brier score / NLL / AUROC (`uncertainty/metrics.py`,
unmodified — already implemented but never reported anywhere for the main
pipeline before this) for each per-node attribute confidence
(color/shape/material/size/existence) and per-edge relation confidence,
split into directional (left_of/right_of/front_of/behind) and occlusion
(occludes/occluded_by) groups since these come from different heads /
formulas and calibrate differently.

Node/edge matching to GT reuses `ordspar.dataset.match_by_bbox_center`
(the same greedy nearest-centroid convention used throughout this repo's
evaluation tooling, e.g. `scripts/check_node_recall.py`). Prefers
`<image_dir>/05_scene_graph/scene_graph.json` over the root-level
`scene_graph.json` if both exist, matching the convention every other
scorer in this codebase already follows (see
`evaluate_clevr_questions_ordspar.py`'s module docstring for why that
matters — the two can silently disagree if a directory has both).

Example:
    python scripts/generate_calibration_report.py \\
        --eval_dir outputs/clevr_spatialocc_10k/full --label heuristic_clevr \\
        --eval_dir outputs/ordspar_full_eval/clevr_spatialocc_10k/full --label ordspar_clevr \\
        --output_dir outputs/calibration_report
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ordspar.dataset import match_by_bbox_center
from uncertainty.metrics import compute_uncertainty_metrics

logger = logging.getLogger(__name__)

ATTRIBUTE_NAMES = ("color", "shape", "material", "size", "existence")
DIRECTIONAL_RELATIONS = frozenset({"left_of", "right_of", "front_of", "behind"})
OCCLUSION_RELATIONS = frozenset({"occludes", "occluded_by"})


def _resolve_scene_graph_path(image_dir: Path) -> "Path | None":
    sg_path = image_dir / "05_scene_graph" / "scene_graph.json"
    if sg_path.is_file():
        return sg_path
    sg_path = image_dir / "scene_graph.json"
    return sg_path if sg_path.is_file() else None


def _find_image_dirs(eval_dir: Path) -> List[Path]:
    return sorted(
        d for d in eval_dir.glob("image_*")
        if d.is_dir() and _resolve_scene_graph_path(d) is not None and (d / "gt_scene_graph.json").is_file()
    )


def collect_calibration_pairs(
    eval_dir: Path,
    match_threshold_px: float = 28.0,
) -> Dict[str, Tuple[List[float], List[bool]]]:
    keys = (*ATTRIBUTE_NAMES, "relation_all", "relation_directional", "relation_occlusion")
    per_key: Dict[str, Tuple[List[float], List[bool]]] = {k: ([], []) for k in keys}

    image_dirs = _find_image_dirs(eval_dir)
    if not image_dirs:
        logger.warning("No usable image dirs (with scene_graph.json + gt_scene_graph.json) under %s", eval_dir)
        return per_key

    for image_dir in image_dirs:
        pred = json.loads(_resolve_scene_graph_path(image_dir).read_text(encoding="utf-8"))
        gt = json.loads((image_dir / "gt_scene_graph.json").read_text(encoding="utf-8"))

        pred_nodes, gt_nodes = pred.get("nodes", []), gt.get("nodes", [])
        if not pred_nodes or not gt_nodes:
            continue
        matches = match_by_bbox_center(
            [n["bbox"] for n in pred_nodes], [n["bbox"] for n in gt_nodes], match_threshold_px,
        )
        pred_to_gt_id = {pred_nodes[pi]["id"]: gt_nodes[gi]["id"] for pi, gi in matches}

        for pi, gi in matches:
            pred_node, gt_node = pred_nodes[pi], gt_nodes[gi]
            for attr in ATTRIBUTE_NAMES:
                if attr == "existence":
                    # Every matched pair is, by construction, a true detection —
                    # existence confidence calibration needs unmatched (false
                    # positive) predictions too, which this bbox-matching loop
                    # doesn't see; skip rather than report a meaningless 100%-positive set.
                    continue
                conf = float(pred_node.get("confidence", {}).get(attr, 0.5))
                correct = pred_node.get(attr) == gt_node.get(attr)
                per_key[attr][0].append(conf)
                per_key[attr][1].append(bool(correct))

        gt_edges = {(e["source"], e["target"], e["relation"]) for e in gt.get("edges", [])}
        for edge in pred.get("edges", []):
            rel = edge.get("relation")
            src_gt = pred_to_gt_id.get(edge.get("source"))
            tgt_gt = pred_to_gt_id.get(edge.get("target"))
            if src_gt is None or tgt_gt is None:
                continue
            conf = float(edge.get("relation_confidence", edge.get("confidence", 0.5)))
            correct = (src_gt, tgt_gt, rel) in gt_edges
            per_key["relation_all"][0].append(conf)
            per_key["relation_all"][1].append(bool(correct))
            if rel in DIRECTIONAL_RELATIONS:
                per_key["relation_directional"][0].append(conf)
                per_key["relation_directional"][1].append(bool(correct))
            elif rel in OCCLUSION_RELATIONS:
                per_key["relation_occlusion"][0].append(conf)
                per_key["relation_occlusion"][1].append(bool(correct))

    return {k: v for k, v in per_key.items() if k != "existence"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a confidence-calibration report (ECE/Brier/NLL/AUROC)")
    parser.add_argument("--eval_dir", action="append", required=True, type=Path,
                         help="Completed evaluation directory (repeat --eval_dir/--label pairs to compare several)")
    parser.add_argument("--label", action="append", required=True,
                         help="Label for the matching --eval_dir, e.g. heuristic_clevr / ordspar_clevr")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs" / "calibration_report")
    parser.add_argument("--match_threshold_px", type=float, default=28.0)
    args = parser.parse_args()

    if len(args.eval_dir) != len(args.label):
        parser.error("--eval_dir and --label must be given the same number of times, in matching order")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, dict] = {}
    for eval_dir, label in zip(args.eval_dir, args.label):
        logger.info("[calibration] %s <- %s", label, eval_dir)
        pairs = collect_calibration_pairs(eval_dir.resolve(), args.match_threshold_px)
        report[label] = {
            key: (compute_uncertainty_metrics(conf, correct) if conf else {"note": "no matched samples"})
            for key, (conf, correct) in pairs.items()
        }
        report[label]["_source_eval_dir"] = str(eval_dir.resolve())

    out_path = args.output_dir / "calibration_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("[calibration] wrote %s", out_path)

    print("\n=== Calibration Summary (ECE — lower is better) ===")
    header = f"{'metric':<22}" + "".join(f"{label:>18}" for label in args.label)
    print(header)
    for key in ("color", "shape", "material", "size", "relation_all", "relation_directional", "relation_occlusion"):
        row = f"{key:<22}"
        for label in args.label:
            m = report[label].get(key, {})
            ece = m.get("ece")
            row += f"{ece:>18.4f}" if isinstance(ece, (int, float)) else f"{'n/a':>18}"
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
