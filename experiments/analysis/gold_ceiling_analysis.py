#!/usr/bin/env python3
"""Gold ceiling decomposition: recall stratification + failure buckets."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.symgrap.clevr_gold_program import execute_clevr_gold_program_traced

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "clevr_test"
DUAL = json.loads((OUTPUT_DIR / "dual_accuracy.json").read_text())
QS = {i: q for i, q in enumerate(json.loads((PROJECT_ROOT / "data/CLEVR_v1.0/questions/CLEVR_val_questions.json").read_text())["questions"])}
SCENES = json.loads((PROJECT_ROOT / "data/CLEVR_v1.0/scenes/CLEVR_val_scenes.json").read_text())["scenes"]


def node_recall(img: int) -> float:
    gt_n = len(SCENES[img]["objects"])
    sg_n = len(json.loads((OUTPUT_DIR / f"image_{img:06d}/scene_graph.json").read_text())["nodes"])
    return sg_n / max(gt_n, 1)


def main() -> None:
    recall_by_img = {i: node_recall(i) for i in range(10)}
    print("=== OBJECT RECALL (nodes / CLEVR GT) ===")
    for i, r in recall_by_img.items():
        gt_n = len(SCENES[i]["objects"])
        sg_n = len(json.loads((OUTPUT_DIR / f"image_{i:06d}/scene_graph.json").read_text())["nodes"])
        print(f"  image_{i:06d}: {sg_n}/{gt_n} = {r:.0%}")

    by_recall = {"100%": [], "80-99%": [], "<80%": []}
    for d in DUAL["details"]:
        img = int(Path(QS[d["question_index"]]["image_filename"]).stem.split("_")[-1])
        r = recall_by_img[img]
        key = "100%" if r >= 0.99 else ("80-99%" if r >= 0.8 else "<80%")
        by_recall[key].append(d["gold_ok"])

    print("\n=== GOLD ACCURACY BY OBJECT RECALL ===")
    for k, vals in by_recall.items():
        ok = sum(vals)
        print(f"  {k:8s} recall: gold {ok}/{len(vals)} = {100*ok/max(len(vals),1):.0f}%")

    # Failure buckets (refined)
    buckets = Counter()
    fails = [d for d in DUAL["details"] if not d["gold_ok"]]
    for d in fails:
        gidx = d["question_index"]
        qrec = QS[gidx]
        img = int(Path(qrec["image_filename"]).stem.split("_")[-1])
        graph = json.loads((OUTPUT_DIR / f"image_{img:06d}/scene_graph.json").read_text())
        _, trace = execute_clevr_gold_program_traced(graph, qrec["program"])
        r = recall_by_img[img]

        if r < 0.8:
            buckets["missing_object (low recall)"] += 1
            continue
        if any("-> 0 nbrs" in t for t in trace):
            buckets["relation_empty (0 neighbors)"] += 1
            continue
        if any("AMBIGUOUS" in t for t in trace):
            buckets["unique_ambiguity"] += 1
            continue
        if any("-> 0 []" in t for t in trace if "filter_" in t):
            buckets["wrong_attribute (filter miss)"] += 1
            continue
        if any("same_" in t for t in trace):
            buckets["same_attr / size bucket"] += 1
            continue
        buckets["other"] += 1

    print("\n=== GOLD FAILURE BUCKETS (53 wrong) ===")
    for k, v in buckets.most_common():
        print(f"  {k:30s} {v:3d} ({100*v/len(fails):.1f}%)")

    print("\n=== GOLD-WRONG ON 100% RECALL IMAGES (attribute/relation only) ===")
    for d in fails:
        img = int(Path(QS[d["question_index"]]["image_filename"]).stem.split("_")[-1])
        if recall_by_img[img] >= 0.99:
            print(f"  idx {d['question_index']:2d} GT={d['gt']:5s} gold={d['gold_pred']:5s} | {d['question'][:60]}")

    # Relation direction sanity (fixed audit)
    print("\n=== EDGE DIRECTION AUDIT (fixed) ===")
    ok_total = bad_total = 0
    for i in range(10):
        sg = json.loads((OUTPUT_DIR / f"image_{i:06d}/scene_graph.json").read_text())
        idx = {n["id"]: n for n in sg["nodes"]}
        for e in sg.get("edges", []):
            rel = e.get("relation")
            if rel not in ("left_of", "right_of", "front_of", "behind"):
                continue
            s, t = e["source"], e["target"]
            if s not in idx or t not in idx:
                continue
            sc, tc = idx[s]["centroid"], idx[t]["centroid"]
            dx, dz = float(tc[0]) - float(sc[0]), float(tc[2]) - float(sc[2])
            ok = False
            if rel == "left_of":
                ok = dx > 0.01
            elif rel == "right_of":
                ok = dx < -0.01
            elif rel == "front_of":
                ok = dz > 0.01
            elif rel == "behind":
                ok = dz < -0.01
            if ok:
                ok_total += 1
            else:
                bad_total += 1
    print(f"  Edges consistent with centroid geometry: {ok_total}/{ok_total+bad_total} ({100*ok_total/max(ok_total+bad_total,1):.0f}%)")

    print("\n=== R1 REGRESSION ===")
    import subprocess
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_compositional_reasoning.py::test_r1_behind_large_cyan_cube", "-q"],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )
    print("  ", r.stdout.strip() or r.stderr.strip())


if __name__ == "__main__":
    main()
