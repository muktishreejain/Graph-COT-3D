"""Phase 4 gate test — counterfactual validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from graphspar3d.core.scene_graph_io import load_scene_graph
from graphspar3d.explain.counterfactual.causal_validation import CausalValidator
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.explain.xai.subgraph_extractor import SubgraphExtractor


def run_test(scene_graph_path: Path, output_dir: Path, question: str) -> bool:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = load_scene_graph(scene_graph_path)
    reasoner = GraphReasoner(graph)
    answer_dict, trace_dict = reasoner.reason(question)

    extractor = SubgraphExtractor()
    evidence = extractor.extract(graph, trace_dict)
    evidence_dict = evidence.to_dict()

    validator = CausalValidator(graph)
    report_path = validator.run_and_save(
        question, answer_dict["answer"], evidence_dict, output_dir
    )

    with open(report_path) as f:
        report = json.load(f)

    assert "node_removal_tests" in report
    assert "edge_removal_tests" in report
    assert "metrics" in report
    assert output_dir.joinpath("node_importance.png").exists()
    assert output_dir.joinpath("causal_importance.png").exists()

    print(f"  ✓  Phase 4 PASSED ({len(report['node_removal_tests'])} node, {len(report['edge_removal_tests'])} edge tests)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_graph", default="outputs/run_20260606_155921/05_scene_graph/scene_graph.json")
    parser.add_argument("--output_dir", default="outputs/test_phase4")
    parser.add_argument("--question", default="What color is the large purple sphere?")
    args = parser.parse_args()
    ok = run_test(Path(args.scene_graph), Path(args.output_dir), args.question)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
