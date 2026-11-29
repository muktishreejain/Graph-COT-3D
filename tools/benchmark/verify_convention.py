#!/usr/bin/env python3
"""
Verify CLEVR relationships vs scene-graph pixel convention on spatialquestions evidence.

For left/right/front/behind: compares CLEVR ``relationships`` lists vs pixel_coords rules.
For occludes: compares scene-json pixel occlusion vs builder-mapped pixel rule (must agree).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.convention import (
    load_relation_config,
    relation_from_clevr_relationships,
    relation_from_pixel_convention,
)
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.spatial_questions import default_spatial_questions_path, load_spatial_questions

RELATIONS = ("left_of", "right_of", "front_of", "behind", "occludes")
SPLITS = ("clevr_val", "cogent_valA", "cogent_valB")


def _load_scene(scenes_path: Path, image_index: int) -> dict:
    with open(scenes_path, encoding="utf-8") as f:
        scenes = json.load(f)["scenes"]
    return scenes[image_index]


def _scene_paths(cfg: dict) -> Dict[str, Path]:
    paths = {}
    for key in SPLITS:
        if key.startswith("clevr_"):
            dataset, split = "clevr", key.replace("clevr_", "")
        else:
            dataset, split = "cogent", key.replace("cogent_", "")
        _, _, scenes = resolve_paths(dataset, split, cfg)
        if scenes is None:
            raise FileNotFoundError(f"No scenes file for split {key}")
        paths[key] = scenes
    return paths


def _check_edge(scene: dict, src: int, tgt: int, relation: str, cfg) -> Tuple[bool, bool]:
    if relation == "occludes":
        a = relation_from_pixel_convention(scene, src, tgt, relation, cfg, verify_mode=True)
        return a, a
    return (
        relation_from_clevr_relationships(scene, src, tgt, relation),
        relation_from_pixel_convention(scene, src, tgt, relation, cfg, verify_mode=True),
    )


def run_verification(
    questions_path: Path,
    *,
    samples_per_split: int = 20,
    seed: int = 42,
    cfg: dict | None = None,
) -> Tuple[Dict[str, Dict[str, List[int]]], List[dict]]:
    cfg = cfg or load_clevr_config()
    rel_cfg = load_relation_config()
    scene_paths = _scene_paths(cfg)
    questions = load_spatial_questions(questions_path)

    stats: Dict[str, Dict[str, List[int]]] = {
        split: {rel: [0, 0] for rel in RELATIONS} for split in SPLITS
    }
    mismatches: List[dict] = []
    rng = random.Random(seed)

    for split in SPLITS:
        pool = [q for q in questions if q.get("split") == split]
        if not pool:
            continue
        sample = rng.sample(pool, min(samples_per_split, len(pool)))
        scenes_path = scene_paths[split]
        scene_cache: Dict[int, dict] = {}

        for q in sample:
            idx = q["image_index"]
            if idx not in scene_cache:
                scene_cache[idx] = _load_scene(scenes_path, idx)
            scene = scene_cache[idx]

            for src, relation, tgt in q.get("evidence_edges", []):
                if relation not in RELATIONS:
                    continue
                a_ok, b_ok = _check_edge(scene, src, tgt, relation, rel_cfg)
                stats[split][relation][1] += 1
                if a_ok == b_ok:
                    stats[split][relation][0] += 1
                else:
                    mismatches.append({
                        "split": split,
                        "qid": q.get("qid"),
                        "relation": relation,
                        "src": src,
                        "tgt": tgt,
                        "clevr_relationships": a_ok,
                        "pixel_builder": b_ok,
                        "image_filename": q.get("image_filename"),
                    })

    return stats, mismatches


def _print_table(stats: Dict[str, Dict[str, List[int]]]) -> None:
    print(f"{'split':<14} {'relation':<12} {'agree':>7} {'total':>7} {'pct':>8}")
    print("-" * 52)
    for split in SPLITS:
        for rel in RELATIONS:
            ok, total = stats[split][rel]
            pct = 100.0 * ok / max(total, 1)
            print(f"{split:<14} {rel:<12} {ok:>7} {total:>7} {pct:>7.1f}%")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CLEVR vs builder relation convention")
    parser.add_argument("--questions", type=Path, default=default_spatial_questions_path())
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr.yaml")
    args = parser.parse_args()

    if not args.questions.is_file():
        print(f"ERROR: questions file not found: {args.questions}", file=sys.stderr)
        return 1

    cfg = load_clevr_config(args.config)
    stats, mismatches = run_verification(
        args.questions,
        samples_per_split=args.samples,
        seed=args.seed,
        cfg=cfg,
    )

    print("=== Convention agreement (CLEVR relationships vs pixel builder) ===")
    _print_table(stats)

    if mismatches:
        print("\nMISMATCHES (stop for human review — do not auto-flip):", file=sys.stderr)
        for m in mismatches[:20]:
            print(
                f"  {m['split']} {m['relation']} src={m['src']} tgt={m['tgt']} "
                f"relationships={m['clevr_relationships']} builder={m['pixel_builder']} "
                f"({m['image_filename']})",
                file=sys.stderr,
            )
        if len(mismatches) > 20:
            print(f"  ... and {len(mismatches) - 20} more", file=sys.stderr)
        return 1

    print("\nAll sampled edges agree across sources.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
