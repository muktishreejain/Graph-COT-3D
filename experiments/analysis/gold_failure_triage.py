#!/usr/bin/env python3
"""Gold-program failure triage — bucket 53 wrong answers by root cause."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.scene_graph_io import build_node_index, get_attribute, node_label, query_relation_neighbors
from graphspar3d.symgrap.clevr_gold_program import CLEVR_RELATION_MAP, execute_clevr_gold_program_traced, gold_program_str

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "clevr_test"
QUESTIONS_FILE = PROJECT_ROOT / "data" / "CLEVR_v1.0" / "questions" / "CLEVR_val_questions.json"
DUAL_FILE = OUTPUT_DIR / "dual_accuracy.json"

# CLEVR val scenes typically contain 3–10 objects
CLEVR_EXPECTED_OBJECTS = (3, 10)


def _load_questions_by_index() -> Dict[int, dict]:
    qs = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]
    return {i: q for i, q in enumerate(qs)}


def _program_funcs(program: list) -> List[str]:
    return [s["function"] for s in program]


def _find_relate_empty_trace(trace: List[str]) -> bool:
    return any("→ 0 nbrs" in t for t in trace)


def _find_ambiguous_unique(trace: List[str]) -> bool:
    return any("AMBIGUOUS" in t for t in trace)


def _filter_miss(graph: dict, program: list) -> str:
    idx = build_node_index(graph)
    for step in program:
        fn = step["function"]
        if not fn.startswith("filter_"):
            continue
        attr = fn.replace("filter_", "")
        val = step["value_inputs"][0]
        if not any(get_attribute(idx[n], attr) == val for n in idx):
            return f"filter_{attr}={val}"
    return ""


def _classify(row: dict, qrec: dict, graph: dict, trace: List[str]) -> Tuple[str, str]:
    n = len(graph.get("nodes", []))
    gt, pred = str(row["gt"]), str(row["gold_pred"])
    funcs = _program_funcs(qrec["program"])
    labels = ", ".join(sorted(node_label(nd) for nd in graph.get("nodes", [])))

    if n < CLEVR_EXPECTED_OBJECTS[0]:
        return "missing_extra_object", f"under-segmented: {n} nodes (expect ≥{CLEVR_EXPECTED_OBJECTS[0]}). [{labels}]"

    if _find_relate_empty_trace(trace) and "relate" in funcs:
        return "wrong_relation", f"relate returned 0 neighbors. nodes={n} [{labels}]"

    miss = _filter_miss(graph, qrec["program"])
    if miss:
        return "wrong_attribute", f"no node matches {miss}. nodes={n} [{labels}]"

    if _find_ambiguous_unique(trace):
        return "wrong_attribute", f"unique picked wrong referent among duplicates. [{labels}]"

    if any(f.startswith("same_") for f in funcs) and pred.isdigit() and gt.isdigit():
        return "wrong_attribute", f"same_attr count pred={pred} gt={gt} (size/color bucket collision). [{labels}]"

    if "union" in funcs and pred.isdigit() and gt.isdigit() and int(pred) < int(gt):
        return "missing_extra_object", f"union under-count pred={pred} gt={gt}. [{labels}]"

    if pred in ("none", "0", "no") and gt not in ("0", "no"):
        if _find_relate_empty_trace(trace):
            return "wrong_relation", trace[-3] if trace else "empty relate"
        return "missing_extra_object", f"empty/false result gold={pred}. [{labels}]"

    if n > CLEVR_EXPECTED_OBJECTS[1] + 2:
        return "missing_extra_object", f"over-segmentation: {n} nodes. [{labels}]"

    return "interpreter_or_subtle", f"gold={pred} gt={gt}; check trace. [{labels}]"


def _relation_direction_audit(graph: dict) -> dict:
    """Sample edge directions vs centroid geometry."""
    idx = build_node_index(graph)
    checks = {"left_ok": 0, "left_bad": 0, "front_ok": 0, "front_bad": 0, "behind_ok": 0, "behind_bad": 0}
    for e in graph.get("edges", []):
        rel = e.get("relation")
        if rel not in ("left_of", "right_of", "front_of", "behind"):
            continue
        s, t = e["source"], e["target"]
        if s not in idx or t not in idx:
            continue
        sc, tc = idx[s]["centroid"], idx[t]["centroid"]
        dx = float(tc[0]) - float(sc[0])
        dz = float(tc[2]) - float(sc[2])
        if rel == "left_of":
            ok = dx < -0.01
            checks["left_ok" if ok else "left_bad"] += 1
        elif rel == "right_of":
            ok = dx > 0.01
            checks["left_ok" if ok else "left_bad"] += 1  # reuse lateral bucket
        elif rel == "front_of":
            ok = dz < -0.01
            checks["front_ok" if ok else "front_bad"] += 1
        elif rel == "behind":
            ok = dz > 0.01
            checks["behind_ok" if ok else "behind_bad"] += 1
    return checks


def main() -> int:
    dual = json.loads(DUAL_FILE.read_text(encoding="utf-8"))
    qs = _load_questions_by_index()
    fails = [d for d in dual["details"] if not d["gold_ok"]]
    buckets: Counter = Counter()
    records = []

    # Per-image node counts + relation audit
    print("\n=== SCENE GRAPH INVENTORY (10 images) ===")
    rel_audit_total = Counter()
    for img in range(10):
        sg = json.loads((OUTPUT_DIR / f"image_{img:06d}" / "scene_graph.json").read_text())
        nn = len(sg.get("nodes", []))
        ne = len(sg.get("edges", []))
        ra = _relation_direction_audit(sg)
        for k, v in ra.items():
            if "bad" in k:
                rel_audit_total[k] += v
            else:
                rel_audit_total[k] += v
        bad_lat = ra.get("left_bad", 0)
        bad_depth = ra.get("front_bad", 0) + ra.get("behind_bad", 0)
        print(f"  image_{img:06d}: {nn} nodes, {ne} edges | lateral_bad={bad_lat} depth_bad={bad_depth}")

    print(f"\n  Aggregate edge-direction consistency: {dict(rel_audit_total)}")

    for row in fails:
        gidx = row["question_index"]
        qrec = qs[gidx]
        img = int(Path(qrec["image_filename"]).stem.split("_")[-1])
        graph = json.loads((OUTPUT_DIR / f"image_{img:06d}" / "scene_graph.json").read_text())
        final, trace = execute_clevr_gold_program_traced(graph, qrec["program"])
        bucket, detail = _classify(row, qrec, graph, trace)
        buckets[bucket] += 1
        records.append({
            "question_index": gidx,
            "question": row["question"][:100],
            "gt": row["gt"],
            "gold_pred": row["gold_pred"],
            "bucket": bucket,
            "detail": detail,
            "trace_tail": trace[-4:],
            "program": gold_program_str(qrec["program"])[:120],
        })

    print("\n=== GOLD FAILURE TRIAGE ===")
    print(f"Gold wrong: {len(fails)}/100 | accuracy {dual['gold_program_accuracy']*100:.1f}%\n")
    print("Bucket histogram:")
    for k, v in buckets.most_common():
        print(f"  {k:25s} {v:3d}  ({100*v/len(fails):5.1f}%)")

    print("\n--- Hand traces (5 representative gold-wrong) ---")
    for rec in records[:5]:
        print(f"\n[idx {rec['question_index']}] {rec['question']}")
        print(f"  GT={rec['gt']} gold={rec['gold_pred']} → {rec['bucket']}")
        print(f"  {rec['detail']}")
        gidx = rec["question_index"]
        qrec = qs[gidx]
        img = int(Path(qrec["image_filename"]).stem.split("_")[-1])
        graph = json.loads((OUTPUT_DIR / f"image_{img:06d}" / "scene_graph.json").read_text())
        _, trace = execute_clevr_gold_program_traced(graph, qrec["program"])
        for line in trace:
            print(line)

    out = OUTPUT_DIR / "gold_failure_triage.json"
    out.write_text(json.dumps({"buckets": dict(buckets), "records": records, "rel_audit": dict(rel_audit_total)}, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
