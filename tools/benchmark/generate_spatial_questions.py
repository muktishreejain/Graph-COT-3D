#!/usr/bin/env python3
"""Regenerate spatialquestions.json from CLEVR scene JSON + val images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.dataset_paths import PROJECT_ROOT
from graphspar3d.benchmark.eval_paths import resolve_eval_images_dir, resolve_spatial_questions_path
from graphspar3d.benchmark.question_generator import DEFAULT_CATEGORIES, _reference_image_filenames, generate_spatial_questions_file
from graphspar3d.benchmark.spatial_questions import spatial_split_key
from graphspar3d.benchmark.spatialocc_10k import BENCHMARK_NAME, generate_spatialocc_10k_file


def _default_gate_image_index(cfg: dict) -> int:
    return int(cfg.get("eval", {}).get("gate", {}).get("image_index", 330))


def _print_questions_verification(questions_path: Path, *, max_show: int = 10) -> None:
    payload = json.loads(questions_path.read_text(encoding="utf-8"))
    questions = payload.get("questions", [])
    meta = payload.get("meta", {})
    print(f"\n=== Verification: {len(questions)} question(s) in {questions_path.name} ===")
    if meta.get("benchmark"):
        print(f"Benchmark: {meta.get('name')} — {meta.get('total_images')} images")
        print(f"Category counts: {json.dumps(meta.get('category_counts', {}))}")
    show = min(max_show, len(questions))
    for i, q in enumerate(questions[:show], start=1):
        print(f"\n[{i}] {q.get('category')} — {q.get('image_filename')}")
        print(f"    Q: {q.get('question')}")
        print(f"    GT: {q.get('answer')}")
        print(f"    Program: {' -> '.join(s['function'] for s in q.get('program', []))}")
    if len(questions) > show:
        print(f"\n… ({len(questions) - show} more questions)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate spatial + occlusion questions")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--images_dir", type=Path, default=None)
    parser.add_argument("--scenes_path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help=f"Question categories (default: all spatial+occlusion)",
    )
    parser.add_argument(
        "--all_images",
        action="store_true",
        help="Generate questions for every scene in scenes JSON (skip 60-scene filter).",
    )
    parser.add_argument(
        "--benchmark",
        choices=("spatialocc_10k",),
        default=None,
        help="Generate ACCV CLEVR-SpatialOcc-10K benchmark (500×20 questions).",
    )
    parser.add_argument("--num_images", type=int, default=None)
    parser.add_argument("--questions_per_image", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--image_index",
        type=int,
        default=None,
        help="Generate for one scene only (default gate image_index when --max_spatial/--max_occlusion set).",
    )
    parser.add_argument(
        "--max_spatial",
        type=int,
        default=None,
        help="Cap spatial questions per scene (prefers spatial_count, spatial_single_hop).",
    )
    parser.add_argument(
        "--max_occlusion",
        type=int,
        default=None,
        help="Cap occlusion questions per scene (prefers occlusion_presence, occlusion_query).",
    )
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    _, _, scenes_path = resolve_paths(
        args.dataset, args.split, cfg, require_images=False,
    )
    if args.scenes_path is not None:
        scenes_path = args.scenes_path.resolve()
    if scenes_path is None or not scenes_path.is_file():
        print(f"FAIL: scenes file missing: {scenes_path}")
        return 1

    out_path = args.output or resolve_spatial_questions_path(cfg, must_exist=False)

    if args.benchmark == "spatialocc_10k":
        bench = cfg.get("eval", {}).get("benchmark", {})
        num_images = args.num_images or int(bench.get("num_images", 500))
        qpi = args.questions_per_image or int(bench.get("questions_per_image", 20))
        seed = args.seed if args.seed is not None else int(bench.get("seed", 42))
        budget = bench.get("category_budget")
        print(f"Generating {BENCHMARK_NAME}: {num_images} images × {qpi} questions (seed={seed})")
        meta = generate_spatialocc_10k_file(
            scenes_path,
            out_path,
            dataset=args.dataset,
            split=args.split,
            num_images=num_images,
            questions_per_image=qpi,
            seed=seed,
            category_budget=budget,
        )
        print(json.dumps({"output": str(out_path), **meta}, indent=2))
        _print_questions_verification(out_path, max_show=2)
        return 0

    single_image = args.image_index
    minimal_mode = args.max_spatial is not None or args.max_occlusion is not None
    if minimal_mode and single_image is None:
        single_image = _default_gate_image_index(cfg)

    require_images = not args.all_images and single_image is None
    images_dir, _, _ = resolve_paths(
        args.dataset, args.split, cfg, require_images=require_images,
    )
    override = resolve_eval_images_dir(cfg, args.dataset, args.split)
    if args.images_dir is not None:
        images_dir = args.images_dir.resolve()
    elif override is not None:
        images_dir = override
    if require_images and not images_dir.is_dir():
        print(f"FAIL: images dir missing: {images_dir}")
        return 1

    cats = args.categories or cfg.get("eval", {}).get("question_categories") or list(DEFAULT_CATEGORIES)
    image_filter = None
    if single_image is not None:
        print(
            f"Generating for image_index={single_image} "
            f"(max_spatial={args.max_spatial}, max_occlusion={args.max_occlusion})"
        )
    elif not args.all_images:
        ref_raw = cfg.get("eval", {}).get("scene_reference_questions")
        if ref_raw:
            ref_path = Path(ref_raw)
            if not ref_path.is_absolute():
                ref_path = PROJECT_ROOT / ref_path
            image_filter = _reference_image_filenames(ref_path, spatial_split_key(args.dataset, args.split))
            if image_filter:
                print(f"Restricting to {len(image_filter)} reference scene(s) from {ref_path.name}")
    else:
        n_scenes = len(json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"])
        print(f"Generating questions for ALL {n_scenes} scenes from {scenes_path.name} (GT from scene JSON only)")

    meta = generate_spatial_questions_file(
        scenes_path,
        images_dir,
        out_path,
        dataset=args.dataset,
        split=args.split,
        categories=cats,
        image_filter=image_filter,
        all_scenes=args.all_images and single_image is None,
        single_image_index=single_image,
        max_spatial=args.max_spatial,
        max_occlusion=args.max_occlusion,
    )
    print(json.dumps({"output": str(out_path), **meta}, indent=2))
    _print_questions_verification(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
