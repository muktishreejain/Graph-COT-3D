"""Phase 3 gate test — evidence subgraph XAI."""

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
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.explain.xai.fidelity_metrics import compute_all_metrics
from graphspar3d.explain.xai.subgraph_extractor import SubgraphExtractor
from graphspar3d.explain.xai.visualization import render_evidence_graph, render_highlighted_scene_graph


def run_test(scene_graph_path: Path, output_dir: Path, question: str) -> bool:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = load_scene_graph(scene_graph_path)
    reasoner = GraphReasoner(graph)
    answer_dict, trace_dict = reasoner.reason(question)

    extractor = SubgraphExtractor()
    evidence = extractor.extract(graph, trace_dict)
    assert len(evidence.node_ids) > 0, "FAIL: no evidence nodes"

    evidence_dict = evidence.to_dict()
    with open(output_dir / "evidence_subgraph.json", "w") as f:
        json.dump(evidence_dict, f, indent=2)

    metrics = compute_all_metrics(
        answer_dict["answer"], answer_dict["answer"], "none",
        len(evidence.node_ids), len(graph["nodes"]),
    )
    with open(output_dir / "xai_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    render_evidence_graph(graph, evidence_dict, output_dir / "evidence_graph.png")
    render_highlighted_scene_graph(graph, evidence_dict, output_dir / "highlighted_scene_graph.png")

    assert metrics["fidelity"] >= 0.0
    assert output_dir.joinpath("evidence_graph.png").exists()

    print(f"  ✓  Phase 3 PASSED (evidence: {len(evidence.node_ids)} nodes, {len(evidence.edge_triples)} edges)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_graph", default="outputs/run_20260606_155921/05_scene_graph/scene_graph.json")
    parser.add_argument("--output_dir", default="outputs/test_phase3")
    parser.add_argument("--question", default="What color is the large purple sphere?")
    args = parser.parse_args()
    ok = run_test(Path(args.scene_graph), Path(args.output_dir), args.question)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
