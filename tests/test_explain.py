"""Dual explainability: counterfactual validation C(x) and Graph Chain-of-Thought."""

from __future__ import annotations

from graphspar3d.explain.counterfactual.causal_validation import CausalValidator
from graphspar3d.explain.counterfactual.node_removal import remove_node, run_node_removal_tests
from graphspar3d.symgrap.graph_cot import build_graph_cot
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from tests.synthetic_scene import make_graph

QUESTION = "How many yellow objects are there?"


def test_remove_node_drops_node_and_incident_edges():
    g = remove_node(make_graph(), "obj_01")
    assert "obj_01" not in {n["id"] for n in g["nodes"]}
    assert all("obj_01" not in (e["source"], e["target"]) for e in g["edges"])


def test_causal_importance_is_answer_change_indicator():
    g = make_graph()
    answer, _ = GraphReasoner(g).reason(QUESTION)
    assert str(answer["answer"]) == "2"
    results = {r["removed_node"]: r for r in run_node_removal_tests(g, ["obj_01", "obj_00"], QUESTION, "2")}
    # removing a yellow object changes the count -> C(x) = 1; removing the red cube does not -> C(x) = 0
    assert results["obj_01"]["answer_changed"] is True and results["obj_01"]["causal_score"] == 1.0
    assert results["obj_00"]["answer_changed"] is False and results["obj_00"]["causal_score"] == 0.0


def test_validator_report_has_metrics():
    report = CausalValidator(make_graph()).validate(
        QUESTION, "2", {"node_ids": ["obj_01", "obj_03"], "edge_triples": []},
    )
    assert report["metrics"]["num_node_tests"] == 2
    assert all(t["answer_changed"] for t in report["node_removal_tests"])


def test_graph_cot_mirrors_the_execution_trace():
    answer, trace = GraphReasoner(make_graph()).reason(QUESTION)
    cot = build_graph_cot(trace, answer)
    assert cot["num_steps"] == len(trace["steps"]) > 0
    assert [s["operation"] for s in cot["steps"]] == [s.get("operation", s.get("op", "step")) for s in trace["steps"]]
    assert cot["summary"].strip().endswith(f"Final answer: {answer['answer']}")
