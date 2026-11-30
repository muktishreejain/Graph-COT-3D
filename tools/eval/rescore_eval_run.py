"""Re-score a finished CLEVR-SpatialOcc-10K evaluation run without re-running perception.

For every image in ``--eval_dir`` this script:

* re-executes each question's functional program on the stored predicted scene graph
  (``image_XXXXXX/scene_graph.json``) and grades the answer;
* recomputes object recall / precision / unmatched-node rate, attribute accuracy and the GT-graph
  ceiling with the current code.

It also reports how many predictions are identical to the run's stored ``clevr_results.json``. The
run directory is only read; the report is printed and optionally written to ``--out``.

Example::

    python tools/eval/rescore_eval_run.py --dataset clevr --split val \
        --eval_dir outputs/clevr_spatialocc_10k/full \
        --questions outputs/clevr_spatialocc_10k/spatialquestions.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match  # noqa: E402
from graphspar3d.benchmark.attribute_eval import compute_attribute_accuracy  # noqa: E402
from graphspar3d.benchmark.dataset_paths import load_clevr_config  # noqa: E402
from graphspar3d.benchmark.image_runner import answer_questions  # noqa: E402
from graphspar3d.benchmark.node_recall import compute_node_recall  # noqa: E402
from graphspar3d.benchmark.spatial_ceiling import compute_spatial_ceiling  # noqa: E402

CATEGORY_GROUP = {
    "spatial_single_hop": "spatial",
    "spatial_multi_hop": "spatial",
    "occlusion_presence": "occlusion",
    "occlusion_count": "occlusion",
    "counterfactual_visibility": "counterfactual",
}


def rescore(eval_dir: Path, questions_path: Path, dataset: str, split: str, config: Path) -> dict:
    """Return a metrics dict for ``eval_dir`` recomputed with the current code."""
    cfg = load_clevr_config(config)
    stored_path = eval_dir / "clevr_results.json"
    stored = {}
    if stored_path.is_file():
        stored = {r["qid"]: r for r in json.loads(stored_path.read_text(encoding="utf-8"))}

    questions = json.loads(questions_path.read_text(encoding="utf-8"))["questions"]
    by_image: dict[int, list] = defaultdict(list)
    for q in questions:
        by_image[int(q["image_index"])].append(q)

    total = correct = same = 0
    group_total: dict[str, int] = defaultdict(int)
    group_correct: dict[str, int] = defaultdict(int)
    missing = []
    for idx in sorted(by_image):
        sg_path = eval_dir / f"image_{idx:06d}" / "scene_graph.json"
        if not sg_path.is_file():
            missing.append(idx)
            continue
        graph = json.loads(sg_path.read_text(encoding="utf-8"))
        for q, r in zip(by_image[idx], answer_questions(graph, by_image[idx], log_questions=False)):
            ok = answers_match(str(r["prediction"]), str(q["answer"]))
            total += 1
            correct += ok
            group = CATEGORY_GROUP.get(q["category"], q["category"])
            group_total[group] += 1
            group_correct[group] += ok
            prev = stored.get(q["qid"])
            same += prev is not None and str(prev["prediction"]) == str(r["prediction"])

    recall = compute_node_recall(eval_dir, dataset, split, cfg, questions_path=questions_path)["aggregate"]
    attrs = compute_attribute_accuracy(eval_dir, dataset, split, cfg, questions_path=questions_path)
    ceiling = compute_spatial_ceiling(eval_dir, dataset, split, cfg, questions_path=questions_path)
    return {
        "eval_dir": str(eval_dir),
        "questions": total,
        "images_missing_scene_graph": missing,
        "predictions_identical_to_stored": same if stored else None,
        "overall_accuracy": round(correct / max(total, 1), 4),
        **{f"{g}_accuracy": round(group_correct[g] / group_total[g], 4) for g in sorted(group_total)},
        "object_recall": recall.get("object_recall"),
        "object_precision": recall.get("object_precision"),
        "unmatched_node_rate": recall.get("duplicate_rate"),
        "attribute_accuracy": attrs.get("attribute_accuracy"),
        "shape_accuracy": attrs.get("shape_accuracy"),
        "color_accuracy": attrs.get("color_accuracy"),
        "size_accuracy": attrs.get("size_accuracy"),
        "gt_graph_accuracy": ceiling.get("gt_graph_accuracy"),
        "perception_gap": ceiling.get("perception_gap"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval_dir", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--dataset", choices=("clevr", "cogent"), required=True)
    ap.add_argument("--split", required=True, help="val (CLEVR) or valB (CoGenT)")
    ap.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    args = ap.parse_args()

    logging.disable(logging.WARNING)
    report = rescore(args.eval_dir, args.questions, args.dataset, args.split, args.config)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
