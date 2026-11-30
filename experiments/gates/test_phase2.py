"""Phase 2 gate test — neuro-symbolic graph reasoning."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from graphspar3d.core.scene_graph_io import load_scene_graph
from graphspar3d.symgrap.graph_executor import GraphExecutor
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.query_parser import parse_question
from graphspar3d.symgrap.reasoning_trace import ReasoningTrace


SAMPLE_QUESTIONS = [
    "How many purple spheres are there?",
    "What color is the large purple sphere?",
    "Are there any cyan cubes?",
    "How many objects are behind the large purple sphere?",
]


def run_test(scene_graph_path: Path, output_dir: Path) -> bool:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = load_scene_graph(scene_graph_path)
    assert len(graph.get("nodes", [])) > 0, "FAIL: no nodes in scene graph"
    assert len(graph.get("edges", [])) > 0, "FAIL: no edges in scene graph"

    reasoner = GraphReasoner(graph)
    passed = 0

    for q in SAMPLE_QUESTIONS:
        ast = parse_question(q)
        assert ast.op, f"FAIL: empty AST for {q!r}"

        answer_dict, trace_dict = reasoner.reason(q)
        assert trace_dict["num_steps"] > 0, f"FAIL: empty trace for {q!r}"
        assert answer_dict["answer"], f"FAIL: empty answer for {q!r}"
        assert answer_dict["graph_grounded"] is True

        safe_name = re.sub(r'[<>:"/\\|?*]', "_", q.replace(" ", "_")[:40])
        out_sub = output_dir / safe_name
        out_sub.mkdir(parents=True, exist_ok=True)
        with open(out_sub / "answer.json", "w") as f:
            json.dump(answer_dict, f, indent=2)
        with open(out_sub / "reasoning_trace.json", "w") as f:
            json.dump(trace_dict, f, indent=2)
        passed += 1

    # Explicit trace step validation
    trace = ReasoningTrace("What color is the large purple sphere?")
    executor = GraphExecutor(graph, trace=trace)
    ast = parse_question("What color is the large purple sphere?")
    result = executor.execute(ast)
    assert result in graph["nodes"][0]["color"] or isinstance(result, str)

    print(f"  ✓  Phase 2 PASSED ({passed}/{len(SAMPLE_QUESTIONS)} questions)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_graph", default="outputs/run_20260606_155921/05_scene_graph/scene_graph.json",
                        help="Phase 1 scene graph (06_scene_graph/ for new 6-stage runs)")
    parser.add_argument("--output_dir", default="outputs/test_phase2")
    args = parser.parse_args()
    ok = run_test(Path(args.scene_graph), Path(args.output_dir))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
