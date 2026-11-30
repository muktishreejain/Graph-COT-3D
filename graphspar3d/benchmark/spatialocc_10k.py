"""CLEVR-SpatialOcc-10K benchmark: 500 images × 20 questions from scene JSON only."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from graphspar3d.benchmark.convention import REL_TO_CLEVR_KEY
from graphspar3d.benchmark.gt_scene_graph import _occlusion_pairs_from_scene, build_gt_scene_graph
from graphspar3d.benchmark.question_generator import (
    REL_PHRASE,
    _anchor_filter,
    _evidence_edges,
    _find_anchors,
    _list_answer,
    _program_steps,
    _short_label,
    _spatial_targets,
)
from graphspar3d.benchmark.spatial_questions import spatial_split_key
from graphspar3d.symgrap.spatial_program import execute_spatial_program

BENCHMARK_NAME = "CLEVR-SpatialOcc-10K"

CATEGORY_BUDGET = {
    "spatial_single_hop": 5,
    "spatial_multi_hop": 5,
    "occlusion_presence": 3,
    "occlusion_count": 3,
    "counterfactual_visibility": 4,
}
QUESTIONS_PER_IMAGE = sum(CATEGORY_BUDGET.values())  # 20

COUNTERFACTUAL_CATEGORY = "counterfactual_visibility"
SPATIAL_SINGLE_SUBTYPES = ("spatial_count", "spatial_single_hop", "spatial_list")


def _multi_hop_targets(scene: dict, anchor_idx: int, rel1: str, rel2: str) -> List[int]:
    mid = _spatial_targets(scene, anchor_idx, rel1)
    if not mid:
        return []
    out: set = set()
    for m in mid:
        out.update(_spatial_targets(scene, m, rel2))
    return sorted(out)


def _multi_hop_program(filt: str, rel1: str, rel2: str, terminal: str) -> List[dict]:
    return [
        {"function": "scene"},
        {"function": filt},
        {"function": "unique"},
        {"function": f"relate_{rel1}"},
        {"function": f"relate_{rel2}"},
        {"function": terminal},
    ]


def _gt_answer(scene: dict, program: List[dict]) -> str:
    graph = build_gt_scene_graph(scene, include_occlusion=True)
    raw = execute_spatial_program(graph, program)
    if isinstance(raw, bool):
        return "yes" if raw else "no"
    return str(raw)


def _base_record(
    *,
    split_key: str,
    image_filename: str,
    image_index: int,
    category: str,
    question: str,
    program: List[dict],
    answer: str,
    qid: str,
    **extra,
) -> dict:
    rec = {
        "split": split_key,
        "image_id": f"{image_index:06d}",
        "image_filename": image_filename,
        "image_index": image_index,
        "category": category,
        "question": question,
        "program": program,
        "answer": answer,
        "qid": qid,
    }
    rec.update(extra)
    return rec


def _generate_single_hop_candidates(scene: dict, split_key: str, image_filename: str, image_index: int) -> List[dict]:
    objs = scene["objects"]
    out: List[dict] = []
    for anchor_idx, anchor_label in _find_anchors(scene):
        obj = objs[anchor_idx]
        filt = _anchor_filter(obj)
        for relation in REL_TO_CLEVR_KEY:
            targets = _spatial_targets(scene, anchor_idx, relation)
            phrase = REL_PHRASE[relation]
            evidence = _evidence_edges(anchor_idx, relation, targets)
            base = dict(
                split_key=split_key,
                image_filename=image_filename,
                image_index=image_index,
                anchor_index=anchor_idx,
                anchor_label=anchor_label,
                relation=relation,
                evidence_edges=evidence,
            )
            out.append({
                **base,
                "subtype": "spatial_count",
                "question": f"How many objects are {phrase} the {anchor_label}?",
                "program": _program_steps(filt, relation, "count"),
                "target_indices": targets,
            })
            if targets:
                out.append({
                    **base,
                    "subtype": "spatial_single_hop",
                    "question": f"What object is {phrase} the {anchor_label}?",
                    "program": _program_steps(filt, relation, "query_label_single"),
                    "target_indices": targets[:1],
                })
            if len(targets) > 1:
                out.append({
                    **base,
                    "subtype": "spatial_list",
                    "question": f"What objects are {phrase} the {anchor_label}?",
                    "program": _program_steps(filt, relation, "query_label"),
                    "target_indices": list(targets),
                })
    return out


def _generate_multi_hop_candidates(scene: dict, split_key: str, image_filename: str, image_index: int) -> List[dict]:
    objs = scene["objects"]
    out: List[dict] = []
    rels = list(REL_TO_CLEVR_KEY.keys())
    for anchor_idx, anchor_label in _find_anchors(scene):
        obj = objs[anchor_idx]
        filt = _anchor_filter(obj)
        for rel1 in rels:
            for rel2 in rels:
                if rel1 == rel2:
                    continue
                targets = _multi_hop_targets(scene, anchor_idx, rel1, rel2)
                if not targets:
                    continue
                p1, p2 = REL_PHRASE[rel1], REL_PHRASE[rel2]
                out.append({
                    "split_key": split_key,
                    "image_filename": image_filename,
                    "image_index": image_index,
                    "anchor_index": anchor_idx,
                    "anchor_label": anchor_label,
                    "relation": f"{rel1}+{rel2}",
                    "question": (
                        f"What object is {p2} an object that is {p1} the {anchor_label}?"
                    ),
                    "program": _multi_hop_program(filt, rel1, rel2, "query_label_single"),
                    "target_indices": targets[:1],
                    "evidence_edges": [[anchor_idx, rel1, targets[0]]],
                })
                if len(targets) > 1:
                    out.append({
                        "split_key": split_key,
                        "image_filename": image_filename,
                        "image_index": image_index,
                        "anchor_index": anchor_idx,
                        "anchor_label": anchor_label,
                        "relation": f"{rel1}+{rel2}",
                        "question": (
                            f"What objects are {p2} objects that are {p1} the {anchor_label}?"
                        ),
                        "program": _multi_hop_program(filt, rel1, rel2, "query_label"),
                        "target_indices": list(targets),
                        "evidence_edges": [[anchor_idx, rel1, t] for t in targets],
                    })
    return out


def _generate_occlusion_presence_candidates(scene: dict, split_key: str, image_filename: str, image_index: int) -> List[dict]:
    objs = scene["objects"]
    occ_pairs = _occlusion_pairs_from_scene(scene)
    by_occluder: Dict[int, List[int]] = defaultdict(list)
    for occluder, occluded in occ_pairs:
        by_occluder[occluder].append(occluded)

    out: List[dict] = []
    seen_occluders = set(by_occluder.keys())
    for occluder_idx, occluded_list in sorted(by_occluder.items()):
        obj = objs[occluder_idx]
        cs = Counter((o["color"], o["shape"]) for o in objs)
        if cs[(obj["color"], obj["shape"])] != 1:
            continue
        anchor_label = _short_label(obj)
        filt = _anchor_filter(obj)
        evidence = [[occluder_idx, "occludes", t] for t in occluded_list]
        out.append({
            "split_key": split_key,
            "image_filename": image_filename,
            "image_index": image_index,
            "anchor_index": occluder_idx,
            "anchor_label": anchor_label,
            "question": f"Is there an object occluded by the {anchor_label}?",
            "program": _program_steps(filt, "occludes", "exist"),
            "target_indices": occluded_list,
            "evidence_edges": evidence,
        })
        out.append({
            "split_key": split_key,
            "image_filename": image_filename,
            "image_index": image_index,
            "anchor_index": occluder_idx,
            "anchor_label": anchor_label,
            "question": f"Does the {anchor_label} occlude any other object?",
            "program": _program_steps(filt, "occludes", "exist"),
            "target_indices": occluded_list,
            "evidence_edges": evidence,
        })

    for anchor_idx, anchor_label in _find_anchors(scene):
        if anchor_idx in seen_occluders:
            continue
        obj = objs[anchor_idx]
        filt = _anchor_filter(obj)
        out.append({
            "split_key": split_key,
            "image_filename": image_filename,
            "image_index": image_index,
            "anchor_index": anchor_idx,
            "anchor_label": anchor_label,
            "question": f"Is there an object occluded by the {anchor_label}?",
            "program": _program_steps(filt, "occludes", "exist"),
            "target_indices": [],
            "evidence_edges": [],
        })
    return out


def _generate_occlusion_count_candidates(scene: dict, split_key: str, image_filename: str, image_index: int) -> List[dict]:
    objs = scene["objects"]
    occ_pairs = _occlusion_pairs_from_scene(scene)
    by_occluder: Dict[int, List[int]] = defaultdict(list)
    for occluder, occluded in occ_pairs:
        by_occluder[occluder].append(occluded)

    out: List[dict] = []
    for occluder_idx, occluded_list in sorted(by_occluder.items()):
        obj = objs[occluder_idx]
        cs = Counter((o["color"], o["shape"]) for o in objs)
        if cs[(obj["color"], obj["shape"])] != 1:
            continue
        anchor_label = _short_label(obj)
        filt = _anchor_filter(obj)
        evidence = [[occluder_idx, "occludes", t] for t in occluded_list]
        out.append({
            "split_key": split_key,
            "image_filename": image_filename,
            "image_index": image_index,
            "anchor_index": occluder_idx,
            "anchor_label": anchor_label,
            "question": f"How many objects does the {anchor_label} occlude?",
            "program": _program_steps(filt, "occludes", "count"),
            "target_indices": occluded_list,
            "evidence_edges": evidence,
        })
        out.append({
            "split_key": split_key,
            "image_filename": image_filename,
            "image_index": image_index,
            "anchor_index": occluder_idx,
            "anchor_label": anchor_label,
            "question": f"How many objects are partially hidden behind the {anchor_label}?",
            "program": _program_steps(filt, "occludes", "count"),
            "target_indices": occluded_list,
            "evidence_edges": evidence,
        })

    out.append({
        "split_key": split_key,
        "image_filename": image_filename,
        "image_index": image_index,
        "question": "How many objects in the scene are occluded?",
        "program": [
            {"function": "scene"},
            {"function": "count_scene_occluded"},
        ],
        "target_indices": sorted({p[1] for p in occ_pairs}),
        "evidence_edges": [[a, "occludes", b] for a, b in occ_pairs],
    })
    return out


def _generate_counterfactual_candidates(scene: dict, split_key: str, image_filename: str, image_index: int) -> List[dict]:
    objs = scene["objects"]
    occ_pairs = _occlusion_pairs_from_scene(scene)
    by_occluder: Dict[int, List[int]] = defaultdict(list)
    for occluder, occluded in occ_pairs:
        by_occluder[occluder].append(occluded)

    out: List[dict] = []
    for occluder_idx, occluded_list in sorted(by_occluder.items()):
        obj = objs[occluder_idx]
        cs = Counter((o["color"], o["shape"]) for o in objs)
        if cs[(obj["color"], obj["shape"])] != 1:
            continue
        anchor_label = _short_label(obj)
        filt = _anchor_filter(obj)
        prog_remove = [
            {"function": "scene"},
            {"function": filt},
            {"function": "unique"},
            {"function": "counterfactual_remove"},
        ]
        out.append({
            "split_key": split_key,
            "image_filename": image_filename,
            "image_index": image_index,
            "anchor_index": occluder_idx,
            "anchor_label": anchor_label,
            "question": f"What becomes visible if the {anchor_label} is removed?",
            "program": prog_remove + [{"function": "query_visibility_gained_single"}],
            "target_indices": occluded_list,
            "evidence_edges": [[occluder_idx, "occludes", t] for t in occluded_list],
            "counterfactual_type": "visibility_on_removal",
        })
        out.append({
            "split_key": split_key,
            "image_filename": image_filename,
            "image_index": image_index,
            "anchor_index": occluder_idx,
            "anchor_label": anchor_label,
            "question": f"How many objects become visible if the {anchor_label} is removed?",
            "program": prog_remove + [{"function": "count_visibility_gained"}],
            "target_indices": occluded_list,
            "evidence_edges": [[occluder_idx, "occludes", t] for t in occluded_list],
            "counterfactual_type": "count_visibility_on_removal",
        })
        if occluded_list:
            hidden = _short_label(objs[occluded_list[0]])
            out.append({
                "split_key": split_key,
                "image_filename": image_filename,
                "image_index": image_index,
                "anchor_index": occluder_idx,
                "anchor_label": anchor_label,
                "question": (
                    f"Would the {hidden} become visible if the {anchor_label} is removed?"
                ),
                "program": prog_remove + [{"function": "exist_visibility_gained"}],
                "target_indices": occluded_list[:1],
                "evidence_edges": [[occluder_idx, "occludes", occluded_list[0]]],
                "counterfactual_type": "visibility_yes_no",
            })

    if occ_pairs:
        out.append({
            "split_key": split_key,
            "image_filename": image_filename,
            "image_index": image_index,
            "question": "Which object is most occluded in the scene?",
            "program": [
                {"function": "scene"},
                {"function": "query_most_occluded"},
            ],
            "target_indices": [],
            "evidence_edges": [[a, "occludes", b] for a, b in occ_pairs],
            "counterfactual_type": "most_occluded",
        })
    return out


def _pick_n(candidates: List[dict], n: int, *, category: str, qid_start: int, scene: dict) -> Tuple[List[dict], int]:
    if n <= 0:
        return [], qid_start
    picked: List[dict] = []
    qid = qid_start
    pool = list(candidates)
    if not pool:
        return [], qid_start
    idx = 0
    while len(picked) < n:
        cand = pool[idx % len(pool)]
        answer = _gt_answer(scene, cand["program"])
        rec = _base_record(
            split_key=cand["split_key"],
            image_filename=cand["image_filename"],
            image_index=cand["image_index"],
            category=category,
            question=cand["question"],
            program=cand["program"],
            answer=answer,
            qid=f"sq_{qid:05d}",
            anchor_index=cand.get("anchor_index"),
            anchor_label=cand.get("anchor_label"),
            relation=cand.get("relation"),
            target_indices=cand.get("target_indices", []),
            evidence_edges=cand.get("evidence_edges", []),
        )
        if category == "spatial_single_hop" and cand.get("subtype"):
            rec["subtype"] = cand["subtype"]
        if category == COUNTERFACTUAL_CATEGORY:
            rec["counterfactual_type"] = cand.get("counterfactual_type")
        picked.append(rec)
        qid += 1
        idx += 1
    return picked, qid


def generate_scene_benchmark_questions(
    scene: dict,
    *,
    image_filename: str,
    image_index: int,
    split_key: str,
    qid_start: int = 0,
    category_budget: Optional[Dict[str, int]] = None,
) -> List[dict]:
    budget = dict(category_budget or CATEGORY_BUDGET)
    qid = qid_start
    questions: List[dict] = []

    single_cands = _generate_single_hop_candidates(scene, split_key, image_filename, image_index)
    batch, qid = _pick_n(single_cands, budget["spatial_single_hop"], category="spatial_single_hop", qid_start=qid, scene=scene)
    questions.extend(batch)

    multi_cands = _generate_multi_hop_candidates(scene, split_key, image_filename, image_index)
    batch, qid = _pick_n(multi_cands, budget["spatial_multi_hop"], category="spatial_multi_hop", qid_start=qid, scene=scene)
    questions.extend(batch)

    occ_pres = _generate_occlusion_presence_candidates(scene, split_key, image_filename, image_index)
    batch, qid = _pick_n(occ_pres, budget["occlusion_presence"], category="occlusion_presence", qid_start=qid, scene=scene)
    questions.extend(batch)

    occ_cnt = _generate_occlusion_count_candidates(scene, split_key, image_filename, image_index)
    batch, qid = _pick_n(occ_cnt, budget["occlusion_count"], category="occlusion_count", qid_start=qid, scene=scene)
    questions.extend(batch)

    cf_cands = _generate_counterfactual_candidates(scene, split_key, image_filename, image_index)
    batch, qid = _pick_n(cf_cands, budget["counterfactual_visibility"], category=COUNTERFACTUAL_CATEGORY, qid_start=qid, scene=scene)
    questions.extend(batch)

    return questions


def generate_spatialocc_10k_file(
    scenes_path: Path,
    output_path: Path,
    *,
    dataset: str = "clevr",
    split: str = "val",
    num_images: int = 500,
    questions_per_image: int = QUESTIONS_PER_IMAGE,
    seed: int = 42,
    category_budget: Optional[Dict[str, int]] = None,
) -> dict:
    """Build CLEVR-SpatialOcc-10K from first ``num_images`` val scenes by image_index."""
    budget = dict(category_budget or CATEGORY_BUDGET)
    if sum(budget.values()) != questions_per_image:
        raise ValueError(
            f"category budget sums to {sum(budget.values())}, expected {questions_per_image}"
        )

    payload = json.loads(scenes_path.read_text(encoding="utf-8"))
    scene_list = sorted(payload["scenes"], key=lambda s: int(s["image_index"]))[:num_images]
    split_key = spatial_split_key(dataset, split)

    all_questions: List[dict] = []
    cat_counts: Dict[str, int] = defaultdict(int)
    qid = 0

    for i, scene in enumerate(scene_list, start=1):
        image_index = int(scene["image_index"])
        image_filename = f"CLEVR_{split}_{image_index:06d}.png"
        batch = generate_scene_benchmark_questions(
            scene,
            image_filename=image_filename,
            image_index=image_index,
            split_key=split_key,
            qid_start=qid,
            category_budget=budget,
        )
        qid += len(batch)
        for q in batch:
            cat_counts[q["category"]] += 1
        all_questions.extend(batch)
        if i % 100 == 0 or i == len(scene_list):
            print(f"  … {i}/{len(scene_list)} scenes, {len(all_questions)} questions", flush=True)

    meta = {
        "name": BENCHMARK_NAME,
        "benchmark": "spatialocc_10k",
        "description": (
            "CLEVR-SpatialOcc-10K: spatial + occlusion + counterfactual visibility questions. "
            "GT answers from CLEVR scene JSON only (never from perception pipeline)."
        ),
        "selection": f"first {num_images} val scenes sorted by image_index (deterministic)",
        "seed": seed,
        "questions_per_image": questions_per_image,
        "category_budget": budget,
        "category_counts": dict(cat_counts),
        "split_stats": {
            split_key: {"scenes_used": len(scene_list), "questions": len(all_questions)},
        },
        "total_questions": len(all_questions),
        "total_images": len(scene_list),
        "gt_source": "CLEVR_val_scenes.json",
        "intended_use": "GraphSpaR3D spatial/occlusion/counterfactual evaluation",
    }

    out = {"meta": meta, "questions": all_questions}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return meta
