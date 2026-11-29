#!/usr/bin/env python3
"""
CLEVR-SpatialOcc-10K evaluation: run the GraphSpaR3D pipeline per image, graph reasoning per question, grade vs GT.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import normalize_answer
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_outputs import print_attribute_block, print_final_block, write_final_result
from graphspar3d.benchmark.eval_paths import (
    resolve_eval_images_dir,
    resolve_eval_output_dir,
    resolve_spatial_questions_path,
)
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.image_runner import (
    answer_questions,
    copy_phase_artifacts,
    enrich_graph,
    run_extended_phases,
    run_perception_pipeline,
    save_image_artifacts,
)
from graphspar3d.benchmark.question_loader import (
    image_folder_name,
    load_questions_by_image,
    resolve_questions_file,
    validate_paths,
)
from graphspar3d.benchmark.report import aggregate_summary, build_result_records, save_outputs, top_failure_categories
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def _process_one_image(
    image_filename: str,
    questions: List[dict],
    images_dir: Path,
    output_dir: Path,
    project_root: Path,
    *,
    force: bool,
    probabilistic: bool,
    device: str,
    has_ground_truth: bool,
    clevr_config: dict,
    use_qwen: bool = False,
    scenes_by_index: Optional[Dict[int, dict]] = None,
    full_artifacts: bool = True,
    log_questions: bool = False,
) -> List[dict]:
    image_path = images_dir / image_filename
    if not image_path.exists():
        logger.error("Image not found: %s", image_path)
        return []

    folder = output_dir / image_folder_name(image_filename)
    predictions_path = folder / "predictions.json"
    if predictions_path.exists() and not force:
        logger.info("[INFO] Skipping %s (already processed, use --force to rerun)", folder.name)
        with open(predictions_path, encoding="utf-8") as f:
            cached = json.load(f).get("predictions", [])
        for p, q in zip(cached, questions):
            if has_ground_truth:
                p["ground_truth"] = q.get("answer")
        return build_result_records(
            folder.name,
            str(image_path),
            cached,
            has_ground_truth=has_ground_truth,
        )

    logger.info("[INFO] Processing image %s (%d questions)", image_filename, len(questions))
    folder.mkdir(parents=True, exist_ok=True)

    gt_graph = None
    if scenes_by_index and questions:
        idx = questions[0].get("image_index")
        if idx is not None and idx in scenes_by_index:
            gt_graph = build_gt_scene_graph(scenes_by_index[idx], include_occlusion=True)
            with open(folder / "gt_scene_graph.json", "w", encoding="utf-8") as f:
                json.dump(gt_graph, f, indent=2)

    pipe = run_perception_pipeline(
        image_path, project_root, device=device, clevr_config=clevr_config,
        skip_visualizations=True,
    )
    scene_graph = enrich_graph(pipe["scene_graph"], probabilistic=probabilistic)
    run_dir = Path(pipe["run_dir"])
    sg_path = Path(pipe["scene_graph_path"])
    if questions and use_qwen:
        try:
            run_extended_phases(
                run_dir, sg_path, questions[0]["question"],
                project_root=project_root,
                use_qwen=use_qwen,
            )
            copy_phase_artifacts(run_dir, folder)
        except Exception as exc:
            logger.warning("Phases 06–09 failed for %s: %s", image_filename, exc)
    elif run_dir.is_dir() and full_artifacts:
        copy_phase_artifacts(run_dir, folder)
    elif run_dir.is_dir():
        from graphspar3d.benchmark.image_runner import copy_gate_artifacts
        copy_gate_artifacts(run_dir, folder)

    q_payloads = []
    for q in questions:
        item = dict(q)
        if has_ground_truth:
            item["ground_truth"] = q.get("answer")
        q_payloads.append(item)

    predictions = answer_questions(
        scene_graph, q_payloads, probabilistic=probabilistic, gt_scene_graph=gt_graph,
        log_questions=log_questions,
    )
    n_correct = 0
    n_graded = 0
    for p, q in zip(predictions, questions):
        if has_ground_truth:
            p["ground_truth"] = q.get("answer")
        gt = q.get("answer")
        if has_ground_truth and gt is not None:
            from graphspar3d.benchmark.answer_matcher import answers_match
            ok = answers_match(p["prediction"], str(gt))
            n_graded += 1
            if ok:
                n_correct += 1
            if log_questions:
                logger.info(
                    "[INFO] %s — pred=%r gt=%r",
                    "Correct" if ok else "Incorrect",
                    p["prediction"],
                    normalize_answer(str(gt)),
                )
    if n_graded and not log_questions:
        logger.info(
            "[INFO] %s — %d/%d correct (%.1f%%)",
            image_filename, n_correct, n_graded, 100.0 * n_correct / n_graded,
        )

    save_image_artifacts(folder, image_path, scene_graph, predictions)
    return build_result_records(
        folder.name,
        str(image_path),
        predictions,
        has_ground_truth=has_ground_truth,
    )


def _worker(kwargs: dict) -> List[dict]:
    return _process_one_image(**kwargs)


def _default_split(cfg: dict, dataset: str) -> str:
    return cfg.get("eval", {}).get("default_split", {}).get(dataset, "val")


def _default_output_dir(cfg: dict, dataset: str, split: str, run_tag: Optional[str]) -> Path:
    return resolve_eval_output_dir(cfg, dataset, split, run_tag)


def _args_to_flags(args: argparse.Namespace) -> Dict[str, Any]:
    flags: Dict[str, Any] = {}
    for key, val in vars(args).items():
        if isinstance(val, Path):
            flags[key] = str(val.resolve()) if val is not None else None
        else:
            flags[key] = val
    return flags


def _write_run_manifest(
    output_dir: Path,
    *,
    dataset: str,
    split: str,
    run_tag: Optional[str],
    images_dir: Path,
    questions_file: Path,
    questions_source: str,
    flags: Dict[str, Any],
) -> None:
    manifest = {
        "dataset": dataset,
        "split": split,
        "run_tag": run_tag or "baseline",
        "images_dir": str(images_dir),
        "questions_file": str(questions_file),
        "questions_source": questions_source,
        "flags": flags,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(output_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def _resolve_eval_paths(
    args: argparse.Namespace,
    cfg: dict,
) -> tuple[Path, Path, str, str]:
    dataset = args.dataset
    split = args.split or _default_split(cfg, dataset)
    resolved_images, resolved_questions, _ = resolve_paths(dataset, split, cfg)

    images_dir = args.images_dir.resolve() if args.images_dir else resolved_images
    if args.questions_file:
        questions_file = args.questions_file.resolve()
    elif args.images_dir is not None:
        qdir = args.questions_dir or args.images_dir.parent.parent / "questions"
        questions_file = resolve_questions_file(qdir, images_dir, None)
    else:
        questions_file = resolved_questions

    return images_dir, questions_file, dataset, split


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate GraphSpaR3D on CLEVR-SpatialOcc-10K (gold-program execution on predicted scene graphs)")
    parser.add_argument("--dataset", choices=("clevr", "cogent"), default="clevr")
    parser.add_argument("--split", default=None, help="Split name (default from configs/clevr.yaml)")
    parser.add_argument("--run_tag", default=None, help="Ablation label (default: baseline)")
    parser.add_argument("--config", type=Path, default=None, help="CLEVR config YAML")
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Spatial questions JSON (default: data/CLEVR_v1.0/questions/spatialquestions.json)",
    )
    parser.add_argument(
        "--questions_file",
        type=Path,
        default=None,
        help="Override: use CLEVR template questions JSON instead of --questions",
    )
    parser.add_argument("--questions_dir", type=Path, default=None)
    parser.add_argument("--images_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--max_questions", type=int, default=None, help="Cap total questions evaluated")
    parser.add_argument("--max_questions_per_image", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip processed images (default behaviour)")
    parser.add_argument("--probabilistic", action="store_true", help="Use relation_probs + probabilistic executor")
    parser.add_argument("--workers", type=int, default=1, help="Parallel image workers (1 recommended for GPU)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_qwen", action="store_true", help="Enable Qwen in phases 06-09")
    parser.add_argument("--no_qwen", action="store_true", help="Disable Qwen even if config enables it")
    parser.add_argument("--verbose", action="store_true", help="Log every question (slow on 15k images)")
    parser.add_argument(
        "--minimal_artifacts",
        action="store_true",
        help="Save only scene_graph + predictions (skip full phase tree copy)",
    )
    args = parser.parse_args()
    _setup_logging(args.verbose)

    cfg = load_clevr_config(args.config)
    dataset = args.dataset
    split = args.split or _default_split(cfg, dataset)
    images_dir, _, scenes_path = resolve_paths(dataset, split, cfg)
    override_images = resolve_eval_images_dir(cfg, dataset, split)
    if args.images_dir is not None:
        images_dir = args.images_dir.resolve()
    elif override_images is not None:
        images_dir = override_images

    scenes_by_index: Dict[int, dict] = {}
    if scenes_path and scenes_path.is_file():
        scenes_by_index = {
            s["image_index"]: s
            for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
        }

    use_qwen = bool(cfg.get("eval", {}).get("use_qwen", False))
    if args.use_qwen:
        use_qwen = True
    if args.no_qwen:
        use_qwen = False

    use_spatial = args.questions_file is None
    if use_spatial:
        spatial_path = (args.questions or resolve_spatial_questions_path(cfg)).resolve()
        if not spatial_path.is_file():
            logger.error("Spatial questions file not found: %s", spatial_path)
            return 1
        _, by_image, spatial_key = load_filtered_spatial_questions(spatial_path, dataset, split, cfg)
        questions_file = spatial_path
        questions_source = spatial_path.name
        if not by_image:
            logger.error("No questions for split %s in %s", spatial_key, spatial_path)
            return 1
        has_ground_truth = True
    else:
        images_dir, questions_file, dataset, split = _resolve_eval_paths(args, cfg)
        by_image, has_ground_truth = load_questions_by_image(questions_file)
        questions_source = questions_file.name
        if not has_ground_truth:
            logger.warning(
                "Questions file has no 'answer' fields — running prediction-only mode."
            )

    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
    else:
        output_dir = _default_output_dir(cfg, dataset, split, args.run_tag)

    output_dir.mkdir(parents=True, exist_ok=True)
    if not questions_file.is_file():
        raise FileNotFoundError(f"Questions file missing: {questions_file}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory missing: {images_dir}")

    by_image = {
        img: qs
        for img, qs in by_image.items()
        if (images_dir / img).is_file()
    }
    by_image = _limit_questions(
        by_image,
        max_images=args.max_images,
        max_questions_per_image=args.max_questions_per_image,
        max_questions=args.max_questions,
    )

    if not by_image:
        logger.error("No images matched between questions and %s", images_dir)
        return 1

    force = args.force and not args.resume
    if args.resume and not args.force:
        force = False

    tasks = []
    for img, qs in sorted(by_image.items()):
        tasks.append({
            "image_filename": img,
            "questions": qs,
            "images_dir": images_dir,
            "output_dir": output_dir,
            "project_root": PROJECT_ROOT,
            "force": force,
            "probabilistic": args.probabilistic,
            "device": args.device,
            "has_ground_truth": has_ground_truth,
            "clevr_config": cfg,
            "use_qwen": use_qwen,
            "scenes_by_index": scenes_by_index,
        })

    log_questions = bool(args.verbose)
    full_artifacts = not args.minimal_artifacts
    for kw in tasks:
        kw["log_questions"] = log_questions
        kw["full_artifacts"] = full_artifacts

    all_rows: List[dict] = []
    workers = max(1, int(args.workers))
    t_eval = time.perf_counter()
    n_tasks = len(tasks)
    if workers == 1:
        for i, kw in enumerate(tasks, start=1):
            logger.info("[PROGRESS] Image %d / %d — %s", i, n_tasks, kw["image_filename"])
            all_rows.extend(_process_one_image(**kw))
            if i % 50 == 0 or i == n_tasks:
                elapsed = time.perf_counter() - t_eval
                rate = i / elapsed if elapsed > 0 else 0
                eta_s = (n_tasks - i) / rate if rate > 0 else 0
                logger.info(
                    "[PROGRESS] %d/%d done (%.1f img/min, ETA %.0f min)",
                    i, n_tasks, rate * 60, eta_s / 60,
                )
    else:
        logger.info("Running with %d worker processes", workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, kw) for kw in tasks]
            for fut in as_completed(futures):
                all_rows.extend(fut.result())

    summary = aggregate_summary(all_rows)
    run_tag = args.run_tag or "baseline"
    save_outputs(
        output_dir,
        all_rows,
        summary,
        dataset=dataset,
        split=split,
        ablation_tag=run_tag,
    )
    flags = _args_to_flags(args)
    flags["split"] = split
    flags["output_dir"] = str(output_dir)
    flags["images_dir"] = str(images_dir)
    flags["questions_file"] = str(questions_file)
    flags["questions"] = str(questions_file)
    _write_run_manifest(
        output_dir,
        dataset=dataset,
        split=split,
        run_tag=args.run_tag,
        images_dir=images_dir,
        questions_file=questions_file,
        questions_source=questions_source,
        flags=flags,
    )

    node_recall = None
    ceiling = None
    attr_eval = None
    try:
        from graphspar3d.benchmark.node_recall import compute_node_recall
        node_recall = compute_node_recall(
            output_dir, dataset, split, cfg, questions_path=questions_file,
        )
        with open(output_dir / "node_recall_report.json", "w", encoding="utf-8") as f:
            json.dump(node_recall, f, indent=2)
        with open(output_dir / "node_recall.json", "w", encoding="utf-8") as f:
            json.dump(node_recall, f, indent=2)
    except Exception as exc:
        logger.warning("Node recall report failed: %s", exc)

    try:
        from graphspar3d.benchmark.attribute_eval import compute_attribute_accuracy
        attr_eval = compute_attribute_accuracy(
            output_dir, dataset, split, cfg, questions_path=questions_file,
        )
        with open(output_dir / "attribute_eval.json", "w", encoding="utf-8") as f:
            json.dump(attr_eval, f, indent=2)
    except Exception as exc:
        logger.warning("Attribute accuracy report failed: %s", exc)

    try:
        from graphspar3d.benchmark.spatial_ceiling import compute_spatial_ceiling
        ceiling = compute_spatial_ceiling(
            output_dir, dataset, split, cfg, questions_path=questions_file,
        )
        with open(output_dir / "spatial_ceiling.json", "w", encoding="utf-8") as f:
            json.dump(ceiling, f, indent=2)
    except Exception as exc:
        logger.warning("Spatial ceiling report failed: %s", exc)

    write_final_result(
        output_dir, summary, node_recall=node_recall, ceiling=ceiling, attr_eval=attr_eval,
    )
    print_final_block(summary, node_recall=node_recall, ceiling=ceiling)
    print_attribute_block(attr_eval)

    print("\n=== CLEVR Evaluation Complete ===")
    print(f"Dataset: {dataset} / {split} (tag={run_tag})")
    print(f"Questions source: {questions_source}")
    print(f"Images: {summary['num_images']}")
    print(f"Questions: {summary['num_questions']}")
    if summary.get("accuracy") is not None:
        print(f"Overall Accuracy: {summary['accuracy'] * 100:.2f}%")
        print("Accuracy By Question Type:")
        for t, acc in summary.get("accuracy_by_type", {}).items():
            print(f"  {t}: {acc * 100:.2f}%")
        fails = [r for r in all_rows if r.get("correct") is False]
        print("Top Failure Categories:")
        for item in top_failure_categories(fails):
            print(f"  {item['category']}: {item['count']}")
    else:
        print("Overall Accuracy: N/A (no ground truth)")
    print(f"Results: {output_dir / 'clevr_results.json'}")
    print(f"Final: {output_dir / 'final_result.json'}")
    print(f"Report: {output_dir / 'final_report.md'}")
    print(f"Manifest: {output_dir / 'run_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
