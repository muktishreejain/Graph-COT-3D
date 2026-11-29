#!/usr/bin/env python3
"""Re-score existing CLEVR scene graphs with parser vs gold-program modes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.symgrap.graph_reasoner import GraphReasoner

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "clevr_test"
QUESTIONS_FILE = PROJECT_ROOT / "data" / "CLEVR_v1.0" / "questions" / "CLEVR_val_questions.json"


def main() -> int:
    results_path = OUTPUT_DIR / "clevr_results.json"
    if not results_path.exists():
        print("Missing", results_path)
        return 1

    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        all_qs = json.load(f)["questions"]
    q_by_key = {}
    qs = json.load(open(QUESTIONS_FILE, encoding="utf-8"))["questions"]
    for i, q in enumerate(qs):
        q_by_key[i] = q
        img = int(Path(q["image_filename"]).stem.split("_")[-1])
        q_by_key[(img, q.get("question_index", 0))] = q

    rows = json.loads(results_path.read_text(encoding="utf-8"))
    parser_ok = gold_ok = 0
    n = 0
    details = []

    for row in rows:
        gt = row.get("ground_truth")
        if gt is None:
            continue
        img_num = int(row["image_id"].split("_")[-1])
        gidx = row.get("question_index", 0)
        qrec = q_by_key.get(gidx)
        if qrec is None:
            for q in qs:
                if q["question"] == row["question"]:
                    qrec = q
                    break
        sg_path = OUTPUT_DIR / row["image_id"] / "scene_graph.json"
        if not qrec or not sg_path.exists():
            continue
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        reasoner = GraphReasoner(sg)
        qtext = row["question"]

        pa, _ = reasoner.reason(qtext)
        ga, _ = reasoner.reason(qtext, gold_program=qrec.get("program"))
        p_ok = answers_match(pa["answer"], str(gt))
        g_ok = answers_match(ga["answer"], str(gt))
        parser_ok += int(p_ok)
        gold_ok += int(g_ok)
        n += 1
        details.append({
            "question_index": row.get("question_index"),
            "question": qtext[:80],
            "gt": gt,
            "parser_pred": pa["answer"],
            "parser_conf": pa.get("confidence"),
            "gold_pred": ga["answer"],
            "parser_ok": p_ok,
            "gold_ok": g_ok,
        })

    print(f"\n=== CLEVR 100-Question Re-Score ===")
    print(f"Parser accuracy:      {parser_ok}/{n} = {100*parser_ok/max(n,1):.1f}%")
    print(f"Gold-program accuracy: {gold_ok}/{n} = {100*gold_ok/max(n,1):.1f}%")
    print(f"Parser gap vs gold:   {gold_ok - parser_ok} questions")

    out = OUTPUT_DIR / "dual_accuracy.json"
    out.write_text(json.dumps({
        "num_questions": n,
        "parser_accuracy": round(parser_ok / max(n, 1), 4),
        "gold_program_accuracy": round(gold_ok / max(n, 1), 4),
        "details": details,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
