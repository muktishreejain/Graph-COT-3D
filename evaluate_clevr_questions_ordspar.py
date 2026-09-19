#!/usr/bin/env python3
"""
JOURNAL EXTENSION — CLEVR evaluation with the learned OrdSpaR scene-graph
backend, in place of the conference version's heuristic
`graph.scene_graph_builder.SceneGraphBuilder`.

Unlike `evaluate_clevr_questions.py` (the CONFERENCE VERSION entry point,
left completely unmodified), this script does NOT re-run Stages 01-04
(SAM2 / DINOv2 attributes / VGGT / lifting) from raw images. It instead
reads the already-cached `01_masks/masks.json` + `03_geometry/objects_3d.json`
from an EXISTING completed pipeline run directory (e.g.
`outputs/clevr_spatialocc_10k/full`, the exact run the conference paper's
Table 2-4 numbers came from — see `paper/provenance.json`) — the same
frozen-perception convention `evaluate_ordspar.py` already uses. This
makes the heuristic-vs-OrdSpaR comparison a genuinely controlled ablation
(byte-identical perception input on both sides) and sidesteps a pre-existing,
unrelated `main.py` import bug (`from pipeline.stage0N_...` — that package
was apparently moved to `uncertainty/pipeline/` without updating the
5 import sites in main.py; flagged separately, not fixed here since it's
out of scope for this journal extension and main.py is the untouched
conference baseline).

Reuses unchanged: the symbolic executor (`reasoning.graph_reasoner.GraphReasoner`
via `clevr.image_runner.answer_questions`) and all scoring/reporting
(`clevr.report`, `scripts.check_node_recall`, `clevr.attribute_eval`,
`scripts.score_spatial_ceiling`, `clevr.eval_outputs`).

IMPORTANT: `check_node_recall.compute_node_recall` / `attribute_eval.compute_attribute_accuracy`
/ `score_spatial_ceiling.compute_spatial_ceiling` all prefer
`<image_dir>/05_scene_graph/scene_graph.json` over the root-level
`scene_graph.json` if both exist. This script therefore writes OrdSpaR's
graph to BOTH locations (never copies the original run's heuristic
`05_scene_graph/scene_graph.json`), so those scorers can't silently pick up
the wrong (heuristic) graph.

Loads the OrdSpaR model + DINOv2 encoder ONCE for the whole run — single
process only.

Example (smoke test before the full run):
    python evaluate_clevr_questions_ordspar.py \\
        --dataset clevr --split val --config configs/clevr_spatialocc_10k.yaml \\
        --run_root outputs/clevr_spatialocc_10k/full \\
        --output_dir outputs/ordspar_full_eval/clevr_spatialocc_10k/full \\
        --ordspar_checkpoint checkpoints/ordspar/ordspar_best.pth \\
        --max_images 5
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from clevr.answer_matcher import answers_match, normalize_answer
from clevr.dataset_paths import load_clevr_config, resolve_paths
from clevr.eval_outputs import print_attribute_block, print_final_block, write_final_result
from clevr.gt_scene_graph import build_gt_scene_graph
from clevr.image_runner import answer_questions, save_image_artifacts
from clevr.ordspar_scene_graph import build_ordspar_scene_graph
from clevr.question_loader import image_folder_name
from clevr.report import aggregate_summary, build_result_records, save_outputs, top_failure_categories
from clevr.spatial_questions import load_filtered_spatial_questions
from models.dinov2_encoder import Dinov2Encoder
from ordspar.model import OrdSpaRSceneGraphModel
from ordspar.symbolic_decoder import SymbolicDecoder
from utils.checkpoint_paths import resolve_dinov2_dir

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def _default_split(cfg: dict, dataset: str) -> str:
    return cfg.get("eval", {}).get("default_split", {}).get(dataset, "val")


def _limit_questions(
    by_image: Dict[str, List[dict]],
    *,
    max_images: Optional[int],
    max_questions_per_image: Optional[int],
    max_questions: Optional[int],
) -> Dict[str, List[dict]]:
    image_names = sorted(by_image.keys())
    if max_images is not None:
        image_names = image_names[:max_images]

    limited: Dict[str, List[dict]] = {}
    total = 0
    for img in image_names:
        qs = by_image[img]
        if max_questions_per_image is not None:
            qs = qs[:max_questions_per_image]
        if max_questions is not None:
            remaining = max_questions - total
            if remaining <= 0:
                break
            qs = qs[:remaining]
        if qs:
            limited[img] = qs
            total += len(qs)
    return limited


def _copy_frozen_perception_inputs(src_image_dir: Path, dst_image_dir: Path) -> None:
    """Copy only the genuinely shared, frozen Stage01/03 artifacts (masks +
    3D geometry) that OrdSpaR itself consumes — deliberately excludes the
    original run's 02/04/05-09 heuristic-pipeline artifacts so nothing
    stale can shadow the OrdSpaR outputs this script writes."""
    for rel in ("01_masks", "03_geometry"):
        src = src_image_dir / rel
        if src.is_dir():
            shutil.copytree(src, dst_image_dir / rel, dirs_exist_ok=True)
    src_image = src_image_dir / "image.png"
    if src_image.is_file():
        shutil.copy2(src_image, dst_image_dir / "image.png")


def _process_one_image_ordspar(
    image_filename: str,
    questions: List[dict],
    run_root: Path,
    output_dir: Path,
    *,
    force: bool,
    scenes_by_index: Dict[int, dict],
    dinov2_encoder: Dinov2Encoder,
    ordspar_model: OrdSpaRSceneGraphModel,
    decoder: SymbolicDecoder,
    log_questions: bool,
) -> "tuple[List[dict], Optional[str]]":
    folder_name = image_folder_name(image_filename)
    src_image_dir = run_root / folder_name
    folder = output_dir / folder_name

    predictions_path = folder / "predictions.json"
    if predictions_path.exists() and not force:
        logger.info("[INFO] Skipping %s (already processed, use --force to rerun)", folder_name)
        with open(predictions_path, encoding="utf-8") as f:
            cached = json.load(f).get("predictions", [])
        for p, q in zip(cached, questions):
            p["ground_truth"] = q.get("answer")
        return build_result_records(folder_name, str(src_image_dir / "image.png"), cached, has_ground_truth=True), None

    if not (src_image_dir / "03_geometry" / "objects_3d.json").exists():
        reason = "no cached 03_geometry/objects_3d.json (image failed in the original run?)"
        logger.warning("[SKIP] %s: %s — skipping", image_filename, reason)
        return [], reason

    logger.info("[INFO] Processing image %s (%d questions)", image_filename, len(questions))
    folder.mkdir(parents=True, exist_ok=True)
    _copy_frozen_perception_inputs(src_image_dir, folder)

    gt_graph = None
    cached_gt_path = src_image_dir / "gt_scene_graph.json"
    if cached_gt_path.is_file():
        with open(cached_gt_path, encoding="utf-8") as f:
            gt_graph = json.load(f)
    elif scenes_by_index and questions:
        idx = questions[0].get("image_index")
        if idx is not None and idx in scenes_by_index:
            gt_graph = build_gt_scene_graph(scenes_by_index[idx], include_occlusion=True)
    if gt_graph is not None:
        with open(folder / "gt_scene_graph.json", "w", encoding="utf-8") as f:
            json.dump(gt_graph, f, indent=2)

    try:
        scene_graph = build_ordspar_scene_graph(
            src_image_dir, dinov2_encoder, ordspar_model, decoder, image_path=str(src_image_dir / "image.png"),
        )
    except ValueError as exc:
        # OrdSpaR's NodeEncoder has a fixed max_objects positional-embedding
        # capacity baked into the trained checkpoint (see
        # ordspar/node_encoder.py). CoGenT scenes occasionally exceed CLEVR's
        # typical object count and overflow it — skip rather than crash the
        # whole run; recorded so coverage is reported honestly, not silently
        # dropped from the denominator.
        reason = f"OrdSpaR forward pass failed: {exc}"
        logger.warning("[SKIP] %s: %s — skipping", image_filename, reason)
        return [], reason
    # Written to BOTH locations — see module docstring on why 05_scene_graph
    # must never be left stale (or absent) here.
    sg_dir = folder / "05_scene_graph"
    sg_dir.mkdir(parents=True, exist_ok=True)
    with open(sg_dir / "scene_graph.json", "w", encoding="utf-8") as f:
        json.dump(scene_graph, f, indent=2)

    q_payloads = [dict(q, ground_truth=q.get("answer")) for q in questions]
    predictions = answer_questions(
        scene_graph, q_payloads, probabilistic=False, gt_scene_graph=gt_graph, log_questions=log_questions,
    )
    n_correct = n_graded = 0
    for p, q in zip(predictions, questions):
        p["ground_truth"] = q.get("answer")
        gt = q.get("answer")
        if gt is not None:
            ok = answers_match(p["prediction"], str(gt))
            n_graded += 1
            n_correct += int(ok)
    if n_graded and not log_questions:
        logger.info("[INFO] %s — %d/%d correct (%.1f%%)",
                     image_filename, n_correct, n_graded, 100.0 * n_correct / n_graded)

    save_image_artifacts(folder, src_image_dir / "image.png", scene_graph, predictions, copy_image=False)
    return build_result_records(folder_name, str(src_image_dir / "image.png"), predictions, has_ground_truth=True), None


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the OrdSpaR (learned) scene-graph backend on CLEVR VQA")
    parser.add_argument("--dataset", choices=("clevr", "cogent"), default="clevr")
    parser.add_argument("--split", default=None)
    parser.add_argument("--run_tag", default="ordspar")
    parser.add_argument("--config", type=Path, default=None,
                         help="e.g. configs/clevr_spatialocc_10k.yaml — must match the run_root's benchmark")
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--run_root", type=Path, required=True,
                         help="Existing completed pipeline run root providing cached Stage01/03 artifacts, "
                              "e.g. outputs/clevr_spatialocc_10k/full")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--max_questions", type=int, default=None)
    parser.add_argument("--max_questions_per_image", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ordspar_checkpoint", type=Path,
                         default=PROJECT_ROOT / "checkpoints" / "ordspar" / "ordspar_best.pth")
    parser.add_argument("--dinov2_dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    _setup_logging(args.verbose)

    cfg = load_clevr_config(args.config)
    dataset = args.dataset
    split = args.split or _default_split(cfg, dataset)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)

    scenes_by_index: Dict[int, dict] = {}
    if scenes_path and scenes_path.is_file():
        scenes_by_index = {s["image_index"]: s for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]}

    from clevr.eval_paths import resolve_spatial_questions_path
    spatial_path = (args.questions or resolve_spatial_questions_path(cfg)).resolve()
    if not spatial_path.is_file():
        logger.error("Spatial questions file not found: %s", spatial_path)
        return 1
    _, by_image, spatial_key = load_filtered_spatial_questions(spatial_path, dataset, split, cfg)
    if not by_image:
        logger.error("No questions for split %s in %s", spatial_key, spatial_path)
        return 1

    run_root = args.run_root.resolve()
    if not run_root.is_dir():
        raise FileNotFoundError(f"run_root not found: {run_root}")
    by_image = {img: qs for img, qs in by_image.items() if (run_root / image_folder_name(img)).is_dir()}
    by_image = _limit_questions(
        by_image, max_images=args.max_images,
        max_questions_per_image=args.max_questions_per_image, max_questions=args.max_questions,
    )
    if not by_image:
        logger.error("No images matched between questions and run_root %s", run_root)
        return 1

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"

    logger.info("[OrdSpaR eval] loading DINOv2 encoder + checkpoint %s", args.ordspar_checkpoint)
    dinov2_dir = args.dinov2_dir or resolve_dinov2_dir()
    dinov2_encoder = Dinov2Encoder(dinov2_dir, device=device)
    dinov2_encoder.load_model()
    ordspar_model = OrdSpaRSceneGraphModel.load_checkpoint(args.ordspar_checkpoint, map_location=device).to(device)
    ordspar_model.eval()
    decoder = SymbolicDecoder()

    all_rows: List[dict] = []
    skipped: Dict[str, str] = {}
    t_eval = time.perf_counter()
    tasks = sorted(by_image.items())
    n_tasks = len(tasks)
    for i, (img, qs) in enumerate(tasks, start=1):
        logger.info("[PROGRESS] Image %d / %d — %s", i, n_tasks, img)
        rows, skip_reason = _process_one_image_ordspar(
            img, qs, run_root, output_dir,
            force=args.force, scenes_by_index=scenes_by_index,
            dinov2_encoder=dinov2_encoder, ordspar_model=ordspar_model, decoder=decoder,
            log_questions=args.verbose,
        )
        all_rows.extend(rows)
        if skip_reason is not None:
            skipped[img] = skip_reason
        if i % 50 == 0 or i == n_tasks:
            elapsed = time.perf_counter() - t_eval
            rate = i / elapsed if elapsed > 0 else 0
            eta_s = (n_tasks - i) / rate if rate > 0 else 0
            logger.info("[PROGRESS] %d/%d done (%.1f img/min, ETA %.0f min)", i, n_tasks, rate * 60, eta_s / 60)

    if skipped:
        logger.warning("[OrdSpaR eval] skipped %d/%d image(s) — see run_manifest.json:skipped_images", len(skipped), n_tasks)

    dinov2_encoder.unload_model()

    summary = aggregate_summary(all_rows)
    save_outputs(output_dir, all_rows, summary, dataset=dataset, split=split, ablation_tag=args.run_tag)

    manifest = {
        "dataset": dataset, "split": split, "run_tag": args.run_tag,
        "scene_graph_backend": "ordspar", "ordspar_checkpoint": str(args.ordspar_checkpoint),
        "source_run_root": str(run_root), "questions_file": str(spatial_path),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "num_images_requested": n_tasks,
        "num_images_skipped": len(skipped),
        "skipped_images": skipped,
    }
    with open(output_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    node_recall = ceiling = attr_eval = None
    try:
        from scripts.check_node_recall import compute_node_recall
        node_recall = compute_node_recall(output_dir, dataset, split, cfg, questions_path=spatial_path)
        with open(output_dir / "node_recall_report.json", "w", encoding="utf-8") as f:
            json.dump(node_recall, f, indent=2)
        with open(output_dir / "node_recall.json", "w", encoding="utf-8") as f:
            json.dump(node_recall, f, indent=2)
    except Exception as exc:
        logger.warning("Node recall report failed: %s", exc)

    try:
        from clevr.attribute_eval import compute_attribute_accuracy
        attr_eval = compute_attribute_accuracy(output_dir, dataset, split, cfg, questions_path=spatial_path)
        with open(output_dir / "attribute_eval.json", "w", encoding="utf-8") as f:
            json.dump(attr_eval, f, indent=2)
    except Exception as exc:
        logger.warning("Attribute accuracy report failed: %s", exc)

    try:
        from scripts.score_spatial_ceiling import compute_spatial_ceiling
        ceiling = compute_spatial_ceiling(output_dir, dataset, split, cfg, questions_path=spatial_path)
        with open(output_dir / "spatial_ceiling.json", "w", encoding="utf-8") as f:
            json.dump(ceiling, f, indent=2)
    except Exception as exc:
        logger.warning("Spatial ceiling report failed: %s", exc)

    write_final_result(output_dir, summary, node_recall=node_recall, ceiling=ceiling, attr_eval=attr_eval)
    print_final_block(summary, node_recall=node_recall, ceiling=ceiling)
    print_attribute_block(attr_eval)

    print("\n=== OrdSpaR CLEVR Evaluation Complete ===")
    print(f"Dataset: {dataset} / {split} (tag={args.run_tag}, backend=ordspar, source_run={run_root})")
    print(f"Images: {summary['num_images']}  Questions: {summary['num_questions']}")
    if summary.get("accuracy") is not None:
        print(f"Overall Accuracy: {summary['accuracy'] * 100:.2f}%")
        for t, acc in summary.get("accuracy_by_type", {}).items():
            print(f"  {t}: {acc * 100:.2f}%")
        fails = [r for r in all_rows if r.get("correct") is False]
        print("Top Failure Categories:")
        for item in top_failure_categories(fails):
            print(f"  {item['category']}: {item['count']}")
    print(f"Results: {output_dir / 'clevr_results.json'}")
    print(f"Final: {output_dir / 'final_result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
