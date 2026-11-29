"""Generate spatial + occlusion questions from official CLEVR scene JSON."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from graphspar3d.benchmark.convention import REL_TO_CLEVR_KEY
from graphspar3d.benchmark.gt_scene_graph import _occlusion_pairs_from_scene
from graphspar3d.benchmark.spatial_questions import spatial_split_key

REL_PHRASE = {
    "left_of": "to the left of",
    "right_of": "to the right of",
    "front_of": "in front of",
    "behind": "behind",
}

SPATIAL_CATEGORIES = (
    "spatial_count",
    "spatial_single_hop",
    "spatial_list",
    "spatial_multi_hop",
)
OCCLUSION_CATEGORIES = (
    "occlusion_presence",
    "occlusion_query",
    "occlusion_count",
)
DEFAULT_CATEGORIES = SPATIAL_CATEGORIES + OCCLUSION_CATEGORIES


def _short_label(obj: dict) -> str:
    return f"{obj['color']} {obj['shape']}"


def _full_label(obj: dict) -> str:
    return f"{obj['size']} {obj['color']} {obj['shape']}"


def _filter_fn(obj: dict, *, use_size: bool) -> str:
    parts = [obj["size"], obj["color"], obj["shape"]] if use_size else [obj["color"], obj["shape"]]
    return "filter_" + "_".join(parts)


def _program_steps(filter_name: str, relation: str, terminal: str) -> List[dict]:
    return [
        {"function": "scene"},
        {"function": filter_name},
        {"function": "unique"},
        {"function": f"relate_{relation}"},
        {"function": terminal},
    ]


def _anchor_filter(obj: dict) -> str:
    """Color+shape filter only — matches predicted scene graphs without reliable size."""
    return _filter_fn(obj, use_size=False)


def _find_anchors(scene: dict) -> List[Tuple[int, str]]:
    """Return (index, anchor_label) for unique color+shape referents."""
    objs = scene["objects"]
    cs = Counter((o["color"], o["shape"]) for o in objs)
    anchors: List[Tuple[int, str]] = []
    seen: set = set()
    for i, o in enumerate(objs):
        key = (o["color"], o["shape"])
        if cs[key] == 1 and key not in seen:
            anchors.append((i, _short_label(o)))
            seen.add(key)
    return anchors


def _spatial_targets(scene: dict, anchor_idx: int, relation: str) -> List[int]:
    key = REL_TO_CLEVR_KEY.get(relation)
    if not key:
        return []
    rels = scene.get("relationships", {})
    if key not in rels or anchor_idx >= len(rels[key]):
        return []
    return sorted(int(j) for j in rels[key][anchor_idx])


def _evidence_edges(anchor_idx: int, relation: str, targets: Sequence[int]) -> List[List]:
    return [[anchor_idx, relation, t] for t in targets]


def _list_answer(scene: dict, targets: Sequence[int]) -> str:
    labels = sorted(_short_label(scene["objects"][t]) for t in targets)
    return "; ".join(labels)


def _apply_question_limits(
    questions: List[dict],
    *,
    max_spatial: Optional[int] = None,
    max_occlusion: Optional[int] = None,
) -> List[dict]:
    """Cap spatial/occlusion counts; prefer count/single_hop and presence/query."""
    if max_spatial is None and max_occlusion is None:
        return questions

    spatial_priority = {
        "spatial_count": 0,
        "spatial_single_hop": 1,
        "spatial_list": 2,
        "spatial_multi_hop": 3,
    }
    occ_priority = {
        "occlusion_presence": 0,
        "occlusion_query": 1,
        "occlusion_count": 2,
    }

    spatial = sorted(
        [q for q in questions if q["category"] in SPATIAL_CATEGORIES],
        key=lambda q: (spatial_priority.get(q["category"], 99), questions.index(q)),
    )
    occ = sorted(
        [q for q in questions if q["category"] in OCCLUSION_CATEGORIES],
        key=lambda q: (occ_priority.get(q["category"], 99), questions.index(q)),
    )

    if max_spatial is not None:
        spatial = spatial[:max_spatial]
    if max_occlusion is not None:
        occ = occ[:max_occlusion]

    return spatial + occ


def generate_scene_questions(
    scene: dict,
    *,
    image_filename: str,
    image_index: int,
    split_key: str,
    categories: Optional[Sequence[str]] = None,
    qid_start: int = 0,
    max_spatial: Optional[int] = None,
    max_occlusion: Optional[int] = None,
) -> List[dict]:
    """Build spatial + occlusion questions for one CLEVR scene."""
    allowed = set(categories or DEFAULT_CATEGORIES)
    objs = scene["objects"]
    questions: List[dict] = []
    qid = qid_start

    for anchor_idx, anchor_label in _find_anchors(scene):
        obj = objs[anchor_idx]
        filt = _anchor_filter(obj)

        for relation in REL_TO_CLEVR_KEY:
            targets = _spatial_targets(scene, anchor_idx, relation)
            phrase = REL_PHRASE[relation]
            evidence = _evidence_edges(anchor_idx, relation, targets)

            if "spatial_count" in allowed:
                questions.append({
                    "split": split_key,
                    "image_filename": image_filename,
                    "image_index": image_index,
                    "category": "spatial_count",
                    "question": f"How many objects are {phrase} the {anchor_label}?",
                    "answer": str(len(targets)),
                    "anchor_index": anchor_idx,
                    "anchor_label": anchor_label,
                    "relation": relation,
                    "target_indices": targets,
                    "program": _program_steps(filt, relation, "count"),
                    "evidence_edges": evidence,
                    "qid": f"sq_{qid:05d}",
                })
                qid += 1

            if not targets:
                continue

            if "spatial_single_hop" in allowed:
                questions.append({
                    "split": split_key,
                    "image_filename": image_filename,
                    "image_index": image_index,
                    "category": "spatial_single_hop",
                    "question": f"What object(s) are {phrase} the {anchor_label}?",
                    "answer": _list_answer(scene, targets[:1]),
                    "anchor_index": anchor_idx,
                    "anchor_label": anchor_label,
                    "relation": relation,
                    "target_indices": targets[:1],
                    "program": _program_steps(filt, relation, "query_label_single"),
                    "evidence_edges": evidence[:1],
                    "qid": f"sq_{qid:05d}",
                })
                qid += 1

            if "spatial_list" in allowed and len(targets) > 1:
                questions.append({
                    "split": split_key,
                    "image_filename": image_filename,
                    "image_index": image_index,
                    "category": "spatial_list",
                    "question": f"What object(s) are {phrase} the {anchor_label}?",
                    "answer": _list_answer(scene, targets),
                    "anchor_index": anchor_idx,
                    "anchor_label": anchor_label,
                    "relation": relation,
                    "target_indices": list(targets),
                    "program": _program_steps(filt, relation, "query_label"),
                    "evidence_edges": evidence,
                    "qid": f"sq_{qid:05d}",
                })
                qid += 1

    occ_pairs = _occlusion_pairs_from_scene(scene)
    by_occluder: Dict[int, List[int]] = defaultdict(list)
    for occluder, occluded in occ_pairs:
        by_occluder[occluder].append(occluded)

    for occluder_idx, occluded_list in sorted(by_occluder.items()):
        obj = objs[occluder_idx]
        cs = Counter((o["color"], o["shape"]) for o in objs)
        if cs[(obj["color"], obj["shape"])] != 1:
            continue
        anchor_label = _short_label(obj)
        filt = _anchor_filter(obj)
        evidence = [[occluder_idx, "occludes", t] for t in occluded_list]

        if "occlusion_presence" in allowed:
            questions.append({
                "split": split_key,
                "image_filename": image_filename,
                "image_index": image_index,
                "category": "occlusion_presence",
                "question": f"Is there an object occluded by the {anchor_label}?",
                "answer": "yes" if occluded_list else "no",
                "anchor_index": occluder_idx,
                "anchor_label": anchor_label,
                "relation": "occludes",
                "target_indices": occluded_list,
                "program": _program_steps(filt, "occludes", "exist"),
                "evidence_edges": evidence,
                "qid": f"sq_{qid:05d}",
            })
            qid += 1

        if not occluded_list:
            continue

        if "occlusion_query" in allowed:
            questions.append({
                "split": split_key,
                "image_filename": image_filename,
                "image_index": image_index,
                "category": "occlusion_query",
                "question": (
                    f"What is behind the {anchor_label} that is partially hidden by it?"
                ),
                "answer": _list_answer(scene, occluded_list[:1]),
                "anchor_index": occluder_idx,
                "anchor_label": anchor_label,
                "relation": "occludes",
                "target_indices": occluded_list[:1],
                "program": _program_steps(filt, "occludes", "query_label_single"),
                "evidence_edges": evidence[:1],
                "qid": f"sq_{qid:05d}",
            })
            qid += 1

        if "occlusion_count" in allowed and len(occluded_list) > 1:
            questions.append({
                "split": split_key,
                "image_filename": image_filename,
                "image_index": image_index,
                "category": "occlusion_count",
                "question": f"How many objects does the {anchor_label} occlude?",
                "answer": str(len(occluded_list)),
                "anchor_index": occluder_idx,
                "anchor_label": anchor_label,
                "relation": "occludes",
                "target_indices": occluded_list,
                "program": _program_steps(filt, "occludes", "count"),
                "evidence_edges": evidence,
                "qid": f"sq_{qid:05d}",
            })
            qid += 1

    return _apply_question_limits(
        questions,
        max_spatial=max_spatial,
        max_occlusion=max_occlusion,
    )


def _reference_image_filenames(
    reference_path: Path,
    split_key: str,
) -> Optional[set]:
    if not reference_path.is_file():
        return None
    payload = json.loads(reference_path.read_text(encoding="utf-8"))
    questions = payload.get("questions", payload)
    return {
        q["image_filename"]
        for q in questions
        if q.get("split") == split_key and q.get("image_filename")
    }


def generate_spatial_questions_file(
    scenes_path: Path,
    images_dir: Path,
    output_path: Path,
    *,
    dataset: str = "clevr",
    split: str = "val",
    categories: Optional[Sequence[str]] = None,
    seed: int = 42,
    image_filter: Optional[Iterable[str]] = None,
    all_scenes: bool = False,
    single_image_index: Optional[int] = None,
    max_spatial: Optional[int] = None,
    max_occlusion: Optional[int] = None,
) -> dict:
    """Generate spatialquestions.json from scenes + images on disk."""
    payload = json.loads(scenes_path.read_text(encoding="utf-8"))
    scenes = payload["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}
    split_key = spatial_split_key(dataset, split)
    allowed_names = set(image_filter) if image_filter is not None else None

    all_questions: List[dict] = []
    qid = 0
    scenes_used = 0
    cat_counts: Dict[str, int] = defaultdict(int)

    if single_image_index is not None:
        scene = scenes_by_index.get(single_image_index)
        if scene is None:
            raise ValueError(f"No scene with image_index={single_image_index} in {scenes_path}")
        image_filename = f"CLEVR_{split}_{single_image_index:06d}.png"
        batch = generate_scene_questions(
            scene,
            image_filename=image_filename,
            image_index=single_image_index,
            split_key=split_key,
            categories=categories,
            qid_start=qid,
            max_spatial=max_spatial,
            max_occlusion=max_occlusion,
        )
        for q in batch:
            cat_counts[q["category"]] += 1
        all_questions.extend(batch)
        scenes_used = 1
    elif all_scenes:
        scene_list = sorted(scenes, key=lambda s: int(s["image_index"]))
        total_scenes = len(scene_list)
        for scene in scene_list:
            image_index = int(scene["image_index"])
            image_filename = f"CLEVR_{split}_{image_index:06d}.png"
            if allowed_names is not None and image_filename not in allowed_names:
                continue
            scenes_used += 1
            if scenes_used % 500 == 0 or scenes_used == total_scenes:
                print(f"  … {scenes_used}/{total_scenes} scenes, {len(all_questions)} questions", flush=True)
            batch = generate_scene_questions(
                scene,
                image_filename=image_filename,
                image_index=image_index,
                split_key=split_key,
                categories=categories,
                qid_start=qid,
            )
            qid += len(batch)
            for q in batch:
                cat_counts[q["category"]] += 1
            all_questions.extend(batch)
    else:
        image_files = sorted(images_dir.glob(f"CLEVR_{split}_*.png"))
        total_files = len(image_files)
        for img_i, img_path in enumerate(image_files, start=1):
            if allowed_names is not None and img_path.name not in allowed_names:
                continue
            stem = img_path.stem
            try:
                image_index = int(stem.rsplit("_", 1)[-1])
            except ValueError:
                continue
            scene = scenes_by_index.get(image_index)
            if scene is None:
                continue
            scenes_used += 1
            if scenes_used % 500 == 0 or img_i == total_files:
                print(f"  … {scenes_used} scenes, {len(all_questions)} questions", flush=True)
            batch = generate_scene_questions(
                scene,
                image_filename=img_path.name,
                image_index=image_index,
                split_key=split_key,
                categories=categories,
                qid_start=qid,
            )
            qid += len(batch)
            for q in batch:
                cat_counts[q["category"]] += 1
            all_questions.extend(batch)

    out = {
        "meta": {
            "name": "spatialquestions",
            "description": (
                "Auto-generated spatial- and occlusion-aware CLEVR questions from "
                "official scene JSON (GT relationships + nearest-behind occlusion)."
            ),
            "camera_convention": "+x = image-right, smaller depth = closer/front",
            "relation_vocab": list(REL_TO_CLEVR_KEY.keys()) + ["occludes"],
            "categories": list(categories or DEFAULT_CATEGORIES),
            "category_counts": dict(cat_counts),
            "split_stats": {
                split_key: {"scenes_used": scenes_used, "questions": len(all_questions)},
            },
            "total_questions": len(all_questions),
            "seed": seed,
            "intended_use": "Spatial + occlusion evaluation for FINAL_FULL_PIPELINE.",
        },
        "questions": all_questions,
    }
    if single_image_index is not None:
        out["meta"]["single_image_index"] = single_image_index
        if max_spatial is not None:
            out["meta"]["max_spatial"] = max_spatial
        if max_occlusion is not None:
            out["meta"]["max_occlusion"] = max_occlusion
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out["meta"]
