"""Load and filter spatialquestions.json for evaluation."""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_SPATIAL_QUESTIONS = PROJECT_ROOT / "data" / "CLEVR_v1.0" / "questions" / "spatialquestions.json"


def spatial_split_key(dataset: str, split: str) -> str:
    if dataset == "clevr":
        return f"clevr_{split}"
    return f"cogent_{split}"


def parse_spatial_split_key(key: str) -> Tuple[str, str]:
    if key.startswith("clevr_"):
        return "clevr", key[len("clevr_") :]
    if key.startswith("cogent_"):
        return "cogent", key[len("cogent_") :]
    raise ValueError(f"Unknown spatial split key: {key!r}")


def default_spatial_questions_path(cfg: Optional[dict] = None) -> Path:
    return resolve_spatial_questions_path(cfg)


def resolve_spatial_questions_path(cfg: Optional[dict] = None) -> Path:
    """Resolved path to spatialquestions.json via config + dataset root."""
    from graphspar3d.benchmark.eval_paths import resolve_spatial_questions_path as _resolve
    return _resolve(cfg)


def load_spatial_questions(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return list(payload.get("questions", payload))


def filter_spatial_questions(
    questions: List[dict],
    dataset: str,
    split: str,
) -> List[dict]:
    key = spatial_split_key(dataset, split)
    return [q for q in questions if q.get("split") == key]


def group_spatial_by_image(questions: List[dict]) -> Dict[str, List[dict]]:
    by_image: Dict[str, List[dict]] = defaultdict(list)
    for q in questions:
        img = q.get("image_filename")
        if img:
            by_image[img].append(q)
    return dict(by_image)


# One question per paper category per image (4 total): balanced 2k subset for Qwen eval.
BALANCED_CATEGORY_SLOTS = (
    ("spatial_single_hop",),
    ("spatial_multi_hop",),
    ("occlusion_presence", "occlusion_count"),  # one Occlusion slot
    ("counterfactual_visibility",),
)


def select_balanced_questions_per_image(
    by_image: Dict[str, List[dict]],
) -> Tuple[List[dict], dict]:
    """
    Pick exactly one question per reasoning category per image (4 per image).

    Deterministic: within each category, lowest qid wins. Occlusion prefers
    occlusion_presence, then occlusion_count.
    """
    selected: List[dict] = []
    stats = {
        "images": 0,
        "questions_per_image": 4,
        "slot_fill": Counter(),
        "missing_slots": Counter(),
    }
    for image_fn in sorted(by_image.keys()):
        stats["images"] += 1
        by_cat: Dict[str, List[dict]] = defaultdict(list)
        for q in by_image[image_fn]:
            by_cat[q.get("category", "")].append(q)
        for slot_idx, cats in enumerate(BALANCED_CATEGORY_SLOTS):
            picked = None
            picked_cat = None
            for cat in cats:
                pool = sorted(by_cat.get(cat, []), key=lambda q: q.get("qid", ""))
                if pool:
                    picked = pool[0]
                    picked_cat = cat
                    break
            if picked is not None:
                selected.append(picked)
                stats["slot_fill"][picked_cat] += 1
            else:
                stats["missing_slots"][cats[0] if len(cats) == 1 else "/".join(cats)] += 1
    selected.sort(key=lambda q: q.get("qid", ""))
    stats["total_questions"] = len(selected)
    return selected, dict(stats)


def select_questions_per_category(
    questions: List[dict],
    per_category: int = 200,
) -> Tuple[List[dict], dict]:
    """
    Sample up to ``per_category`` questions per raw benchmark category (deterministic by qid).

    Categories: spatial_single_hop, spatial_multi_hop, occlusion_presence,
    occlusion_count, counterfactual_visibility.
    """
    by_cat: Dict[str, List[dict]] = defaultdict(list)
    for q in questions:
        by_cat[q.get("category", "unknown")].append(q)

    selected: List[dict] = []
    category_counts: Dict[str, int] = {}
    for cat in sorted(by_cat.keys()):
        pool = sorted(by_cat[cat], key=lambda q: q.get("qid", ""))
        take = pool if per_category <= 0 else pool[:per_category]
        selected.extend(take)
        category_counts[cat] = len(take)

    selected.sort(key=lambda q: q.get("qid", ""))
    return selected, {
        "strategy": "per_category",
        "per_category": per_category,
        "category_counts": category_counts,
        "total_questions": len(selected),
    }


def load_filtered_spatial_questions(
    questions_path: Path,
    dataset: str,
    split: str,
    cfg: Optional[dict] = None,
) -> Tuple[List[dict], Dict[str, List[dict]], str]:
    """Return (flat list, by_image map, spatial split key)."""
    all_qs = load_spatial_questions(questions_path)
    filtered = filter_spatial_questions(all_qs, dataset, split)
    if cfg:
        cats = cfg.get("eval", {}).get("question_categories")
        if cats:
            allowed = set(cats)
            filtered = [q for q in filtered if q.get("category") in allowed]
    return filtered, group_spatial_by_image(filtered), spatial_split_key(dataset, split)
