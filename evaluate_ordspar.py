"""
Evaluate OrdSpaR (ordspar/) — Stage 9.

Generates OrdSpaR scene graph predictions for a completed pipeline run's
images (reusing objects_3d.json/masks.json + the cached gt_scene_graph.json
already produced by clevr/gt_scene_graph.py — exactly the same inputs
train_ordspar.py's dataset uses, see ordspar/dataset.py), writes them into
the directory layout the existing GraphSpaR evaluation tooling already
expects, then either invokes or prints the command for the existing,
UNMODIFIED evaluation entry points:

  - sg_quality_eval/pipeline.py (GED, consistency, executability, graph
    stats) via --run_sg_quality_eval, or manually:
        python evaluate_scene_graph_quality.py --root <output_root>
  - clevr/paper_metrics.py::compute_scene_graph_quality (Table-2-style
    metrics: edge precision/recall, node recall, QA/graph accuracy) — not
    invoked here since it needs a --dataset/--split matching the original
    CLEVR run; point it at <output_root> directly.
  - uncertainty/metrics.py::compute_uncertainty_metrics (ECE/Brier/NLL/
    AUROC) for node-attribute and edge-relation confidence calibration —
    this script only collects the (confidence, correct) pairs; the
    calibration math itself is untouched.

No evaluation logic is reimplemented here — this script only produces
inputs those existing tools already consume, in the shape they already
expect (`sg_quality_eval/io_utils.py::discover_pairs_from_root`).

Example:
    python evaluate_ordspar.py \\
        --run_root outputs/final_full_validation_paper/full \\
        --output_root outputs/ordspar_eval/full \\
        --checkpoint checkpoints/ordspar/ordspar_best.pth \\
        --run_sg_quality_eval
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.dinov2_encoder import Dinov2Encoder
from ordspar.dataset import find_run_image_dirs, match_by_bbox_center
from ordspar.model import OrdSpaRSceneGraphModel
from ordspar.pipeline_adapter import build_object_feature_bundles
from ordspar.symbolic_decoder import SymbolicDecoder
from uncertainty.metrics import compute_uncertainty_metrics
from utils.checkpoint_paths import resolve_dinov2_dir

logger = logging.getLogger(__name__)

ATTRIBUTE_NAMES = ("color", "shape", "material", "size")


def generate_predictions(
    run_root: Path,
    output_root: Path,
    model: OrdSpaRSceneGraphModel,
    decoder: SymbolicDecoder,
    dinov2_encoder: Dinov2Encoder,
) -> List[Path]:
    """For each usable image dir under `run_root`, run OrdSpaR inference and
    write `scene_graph.json` + a copy of `gt_scene_graph.json` into
    `output_root/<image_name>/` — the exact layout
    `sg_quality_eval.io_utils.discover_pairs_from_root` expects, so the
    existing evaluation entry point needs zero changes to consume it.
    """
    run_root = Path(run_root)
    output_root = Path(output_root)
    image_dirs = find_run_image_dirs(run_root)
    if not image_dirs:
        raise ValueError(f"No usable pipeline run image directories found under {run_root}")

    written: List[Path] = []
    model.eval()
    for image_dir in image_dirs:
        masks_dir = image_dir / "01_masks"
        geometry_dir = image_dir / "03_geometry"
        with open(geometry_dir / "objects_3d.json", encoding="utf-8") as f:
            objects_3d = json.load(f)["objects"]
        with open(masks_dir / "masks.json", encoding="utf-8") as f:
            masks_json = json.load(f)
        image_size = tuple(masks_json.get("image_size", [480, 320]))
        mask_meta_by_id = {m["id"]: m for m in masks_json.get("masks", [])}

        bundles = build_object_feature_bundles(objects_3d, masks_dir, dinov2_encoder, mask_meta_by_id)
        if not bundles:
            logger.warning("[OrdSpaR eval] %s: no objects, skipping", image_dir)
            continue

        with torch.no_grad():
            graph_dict = model.infer_scene_graph(
                bundles, float(image_size[0]), float(image_size[1]), decoder,
                image_path=str(image_dir / "image.png"),
            )

        out_dir = output_root / image_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "scene_graph.json", "w", encoding="utf-8") as f:
            json.dump(graph_dict, f, indent=2)
        shutil.copy(image_dir / "gt_scene_graph.json", out_dir / "gt_scene_graph.json")
        written.append(out_dir)

    logger.info("[OrdSpaR eval] wrote %d predictions to %s", len(written), output_root)
    return written


def collect_calibration_pairs(
    pred_dirs: List[Path],
    match_threshold_px: float = 28.0,
) -> Dict[str, Tuple[List[float], List[bool]]]:
    """Matches predicted vs. GT nodes (bbox-center, `match_by_bbox_center`)
    in each written pair and collects (confidence, correct) lists for each
    attribute plus edge relations — the exact input shape
    `uncertainty.metrics.compute_uncertainty_metrics` expects. No
    calibration math happens here.
    """
    per_key: Dict[str, Tuple[List[float], List[bool]]] = {k: ([], []) for k in (*ATTRIBUTE_NAMES, "relation")}

    for out_dir in pred_dirs:
        pred = json.loads((out_dir / "scene_graph.json").read_text(encoding="utf-8"))
        gt = json.loads((out_dir / "gt_scene_graph.json").read_text(encoding="utf-8"))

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
                conf = float(pred_node.get("confidence", {}).get(attr, 0.5))
                correct = pred_node.get(attr) == gt_node.get(attr)
                per_key[attr][0].append(conf)
                per_key[attr][1].append(bool(correct))

        gt_edges = {(e["source"], e["target"], e["relation"]) for e in gt.get("edges", [])}
        for edge in pred.get("edges", []):
            src_gt = pred_to_gt_id.get(edge["source"])
            tgt_gt = pred_to_gt_id.get(edge["target"])
            if src_gt is None or tgt_gt is None:
                continue
            conf = float(edge.get("relation_confidence", edge.get("confidence", 0.5)))
            correct = (src_gt, tgt_gt, edge["relation"]) in gt_edges
            per_key["relation"][0].append(conf)
            per_key["relation"][1].append(bool(correct))

    return per_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OrdSpaR (ordspar/) — Stage 9")
    parser.add_argument("--run_root", type=Path, required=True,
                         help="Completed pipeline run root, e.g. outputs/<run>/full")
    parser.add_argument("--output_root", type=Path, required=True,
                         help="Where to write scene_graph.json predictions (mirrors sg_quality_eval's expected layout)")
    parser.add_argument("--checkpoint", type=Path, default=None,
                         help="OrdSpaR checkpoint; omit to evaluate randomly-initialized weights (sanity check only)")
    parser.add_argument("--dinov2_dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--match_threshold_px", type=float, default=28.0)
    parser.add_argument("--calibration_output", type=Path, default=None,
                         help="Defaults to <output_root>/ordspar_calibration_report.json")
    parser.add_argument("--run_sg_quality_eval", action="store_true",
                         help="Invoke the existing, unmodified sg_quality_eval.pipeline.main() afterward")
    parser.add_argument("--sg_quality_eval_output_dir", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    dinov2_dir = args.dinov2_dir or resolve_dinov2_dir()
    dinov2_encoder = Dinov2Encoder(dinov2_dir, device=device)
    dinov2_encoder.load_model()  # frozen — feature extraction only, no gradients

    if args.checkpoint:
        # the checkpoint's saved config already carries the correct dino_dim
        model = OrdSpaRSceneGraphModel.load_checkpoint(args.checkpoint, map_location=device).to(device)
    else:
        logger.warning("[OrdSpaR eval] no --checkpoint given — evaluating randomly-initialized weights (sanity check only)")
        model = OrdSpaRSceneGraphModel.from_dinov2_encoder(dinov2_encoder).to(device)
    decoder = SymbolicDecoder()

    args.output_root.mkdir(parents=True, exist_ok=True)
    pred_dirs = generate_predictions(args.run_root, args.output_root, model, decoder, dinov2_encoder)
    dinov2_encoder.unload_model()

    if not pred_dirs:
        logger.warning("[OrdSpaR eval] no predictions written, nothing to evaluate")
        return

    calibration_pairs = collect_calibration_pairs(pred_dirs, args.match_threshold_px)
    calibration_report = {}
    for key, (confidences, correct) in calibration_pairs.items():
        calibration_report[key] = (
            compute_uncertainty_metrics(confidences, correct) if confidences else {"note": "no matched samples"}
        )
    calibration_output = args.calibration_output or (args.output_root / "ordspar_calibration_report.json")
    with open(calibration_output, "w", encoding="utf-8") as f:
        json.dump(calibration_report, f, indent=2)
    logger.info("[OrdSpaR eval] calibration report -> %s", calibration_output)

    if args.run_sg_quality_eval:
        # Existing, unmodified entry point — reused verbatim, not rewritten.
        from sg_quality_eval.pipeline import main as sg_quality_eval_main

        argv = ["--root", str(args.output_root)]
        if args.sg_quality_eval_output_dir:
            argv += ["--output-dir", str(args.sg_quality_eval_output_dir)]
        logger.info("[OrdSpaR eval] invoking sg_quality_eval.pipeline.main(%s)", argv)
        sg_quality_eval_main(argv)
    else:
        logger.info(
            "[OrdSpaR eval] to run the full GraphSpaR evaluation suite (GED, consistency, "
            "executability, graph stats), run:\n    python evaluate_scene_graph_quality.py --root %s\n"
            "or re-run this script with --run_sg_quality_eval.",
            args.output_root,
        )
        logger.info(
            "[OrdSpaR eval] for Table-2-style metrics (edge precision/recall, node recall, "
            "QA/graph accuracy), see clevr/paper_metrics.py::compute_scene_graph_quality "
            "(needs a --dataset/--split matching the original CLEVR run)."
        )


if __name__ == "__main__":
    main()
