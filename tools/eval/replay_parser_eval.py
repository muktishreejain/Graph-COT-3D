#!/usr/bin/env python3
"""Parser-setting vs gold-program replay on saved CLEVR-SpatialOcc-10K scene graphs.

Re-executes every benchmark question on the *already predicted* scene graph of an
eval run (no perception is re-run):

  - gold:   GraphReasoner.reason(q, gold_program=program)   (setting used for the paper)
  - parser: GraphReasoner.reason(q)  -> rule-based graphspar3d/symgrap/query_parser.py

Also reports strict (order-insensitive exact list) accuracy next to the lenient
graphspar3d.benchmark.answer_matcher.answers_match used in the paper, and a per-(category, subtype)
majority-answer baseline computed from the question file.

Writes only to --out_dir; the source eval run is never modified.

Example:
  python tools/eval/replay_parser_eval.py \
      --eval_dir outputs/clevr_spatialocc_10k/node_harm_fix_n500 \
      --questions outputs/clevr_spatialocc_10k/spatialquestions.json \
      --out_dir outputs/parser_replay/clevr
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match, normalize_answer  # noqa: E402
from graphspar3d.symgrap.graph_reasoner import GraphReasoner  # noqa: E402


def _canon(ans: str) -> str:
    return "; ".join(sorted(x.strip() for x in normalize_answer(str(ans)).split(";")))


def _load_graph(eval_dir: Path, image_index: int) -> dict | None:
    folder = eval_dir / f"image_{image_index:06d}"
    for p in (folder / "scene_graph.json", folder / "05_scene_graph" / "scene_graph.json"):
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval_dir", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--max_images", type=int, default=None)
    args = ap.parse_args()

    logging.disable(logging.WARNING)
    questions = json.loads(args.questions.read_text(encoding="utf-8"))["questions"]
    by_image: dict[int, list] = defaultdict(list)
    for q in questions:
        by_image[int(q["image_index"])].append(q)
    images = sorted(by_image)[: args.max_images] if args.max_images else sorted(by_image)

    rows = []
    missing_graphs = []
    for idx in images:
        sg = _load_graph(args.eval_dir, idx)
        if sg is None:
            missing_graphs.append(idx)
            continue
        reasoner = GraphReasoner(sg)
        for q in by_image[idx]:
            gold_ans, _ = reasoner.reason(q["question"], gold_program=q["program"])
            parse_ans, parse_trace = reasoner.reason(q["question"])
            gp, pp, gt = str(gold_ans["answer"]), str(parse_ans["answer"]), str(q["answer"])
            rows.append({
                "qid": q["qid"],
                "image_index": idx,
                "category": q["category"],
                "subtype": q.get("subtype") or q.get("counterfactual_type") or q["category"],
                "ground_truth": gt,
                "gold_prediction": normalize_answer(gp),
                "parser_prediction": normalize_answer(pp),
                "parser_program": parse_trace.get("compiled_program"),
                "parser_compile_failed": pp.strip().lower() == "cannot compile",
                "gold_correct": answers_match(normalize_answer(gp), gt),
                "gold_correct_strict": _canon(gp) == _canon(gt),
                "parser_correct": answers_match(normalize_answer(pp), gt),
                "parser_correct_strict": _canon(pp) == _canon(gt),
            })

    def _agg(sel):
        n = len(sel)
        if not n:
            return {"n": 0}
        return {
            "n": n,
            "gold_accuracy": round(sum(r["gold_correct"] for r in sel) / n, 4),
            "gold_accuracy_strict": round(sum(r["gold_correct_strict"] for r in sel) / n, 4),
            "parser_accuracy": round(sum(r["parser_correct"] for r in sel) / n, 4),
            "parser_accuracy_strict": round(sum(r["parser_correct_strict"] for r in sel) / n, 4),
            "parser_compile_failure_rate": round(sum(r["parser_compile_failed"] for r in sel) / n, 4),
        }

    by_cat: dict[str, list] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    groups: dict[tuple, list] = defaultdict(list)
    for q in questions:
        if int(q["image_index"]) in images:
            groups[(q["category"], q.get("subtype") or q.get("counterfactual_type"))].append(q["answer"])
    maj: dict[str, list] = defaultdict(lambda: [0, 0])
    for (cat, _), answers in groups.items():
        maj[cat][0] += len(answers)
        maj[cat][1] += Counter(answers).most_common(1)[0][1]

    summary = {
        "eval_dir": str(args.eval_dir),
        "questions": str(args.questions),
        "images": len(images) - len(missing_graphs),
        "missing_graphs": missing_graphs,
        "overall": _agg(rows),
        "by_category": {c: _agg(v) for c, v in sorted(by_cat.items())},
        "majority_baseline": {
            "by_category": {c: round(v[1] / v[0], 4) for c, v in sorted(maj.items())},
            "overall": round(sum(v[1] for v in maj.values()) / max(sum(v[0] for v in maj.values()), 1), 4),
            "note": "most frequent GT answer per (category, subtype), computed on the question file",
        },
        "matcher_note": "lenient = graphspar3d.benchmark.answer_matcher.answers_match (paper); strict = order-insensitive exact list match",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
