#!/usr/bin/env python3
"""Smoke test: spatial program execution on GT scene graphs (no perception)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions
from graphspar3d.symgrap.graph_reasoner import GraphReasoner


def _gt_graph(scene: dict) -> dict:
    nodes = []
    for i, o in enumerate(scene["objects"]):
        nodes.append({
            "id": f"obj_{i:02d}",
            "label": f"{o['size']} {o['color']} {o['shape']}",
            "color": o["color"],
            "shape": o["shape"],
            "size": o["size"],
            "material": o["material"],
            "centroid": o["3d_coords"],
            "confidence": {"existence": 1.0},
        })
    edges = []
    rels = scene["relationships"]
    for rel, key in (
        ("right_of", "right"),
        ("left_of", "left"),
        ("front_of", "front"),
        ("behind", "behind"),
    ):
        for i, nbrs in enumerate(rels[key]):
            for j in nbrs:
                edges.append({"source": f"obj_{j:02d}", "target": f"obj_{i:02d}", "relation": rel})
    return {"nodes": nodes, "edges": edges}


def main() -> int:
    cfg = load_clevr_config()
    spatial_path = PROJECT_ROOT / "data" / "CLEVR_v1.0" / "questions" / "spatialquestions.json"
    questions, _, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    _, _, scenes_path = resolve_paths("clevr", "val", cfg)
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]

    ok = 0
    for q in questions[:5]:
        scene = scenes[q["image_index"]]
        graph = _gt_graph(scene)
        ans, _ = GraphReasoner(graph).reason(q["question"], gold_program=q["program"])
        if answers_match(str(ans["answer"]), str(q["answer"])):
            ok += 1
        else:
            print("FAIL", q["qid"], "gt=", q["answer"], "pred=", ans["answer"])
    print(f"spatial program smoke: {ok}/5 on GT graphs")
    return 0 if ok == 5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
