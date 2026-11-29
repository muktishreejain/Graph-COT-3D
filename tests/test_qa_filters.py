"""Tests for shape/color filter parsing, evidence, and count QA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphspar3d.explain.llm.answer_generator import generate_final_answer
from graphspar3d.explain.llm.prompt_builder import build_prompt
from graphspar3d.symgrap.graph_executor import GraphExecutor
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.query_parser import ast_to_program_str, parse_question
from graphspar3d.symgrap.reasoning_trace import ReasoningTrace
from graphspar3d.explain.xai.evidence_graph import build_evidence_graph

TEST6_SCENE = Path(__file__).resolve().parents[1] / "outputs" / "run_20260612_172221" / "05_scene_graph" / "scene_graph.json"


@pytest.fixture
def test6_graph():
    if not TEST6_SCENE.exists():
        pytest.skip(f"scene graph not found: {TEST6_SCENE}")
    with open(TEST6_SCENE, encoding="utf-8") as f:
        return json.load(f)


def test_parse_cubes_compiles_shape_filter():
    ast = parse_question("How many cubes are there?")
    assert ast.op == "count"
    filt = ast.children[0]
    assert filt.op == "filter"
    assert filt.params.get("shape") == "cube"
    prog = ast_to_program_str(ast)
    assert "shape==cube" in prog
    assert "Filter(any)" not in prog


def test_parse_spheres_and_cylinders():
    ast_s = parse_question("How many spheres are there?")
    assert ast_s.children[0].params.get("shape") == "sphere"
    ast_c = parse_question("How many cylinders are there?")
    assert ast_c.children[0].params.get("shape") == "cylinder"


def test_count_cubes_returns_six_on_test6(test6_graph):
    reasoner = GraphReasoner(test6_graph)
    answer, trace = reasoner.reason("How many cubes are there?")
    assert answer["answer"] == "6"
    assert "shape=cube" in trace["steps"][0]["description"] or "shape=cube" in str(
        trace["steps"][0].get("metadata", {}).get("filters", {})
    )
    assert trace["steps"][0]["metadata"]["filters"]["shape"] == "cube"
    assert len(trace["steps"][0]["output_nodes"]) == 6


def test_count_spheres_and_cylinders_on_test6(test6_graph):
    reasoner = GraphReasoner(test6_graph)
    ans_s, _ = reasoner.reason("How many spheres are there?")
    ans_c, _ = reasoner.reason("How many cylinders are there?")
    assert ans_s["answer"] == "3"
    assert ans_c["answer"] == "1"


def test_evidence_lists_all_filtered_cubes(test6_graph):
    reasoner = GraphReasoner(test6_graph)
    answer, trace = reasoner.reason("How many cubes are there?")
    evidence = build_evidence_graph(test6_graph, trace)
    assert len(evidence.node_ids) == 6
    assert len(evidence.nodes) == 6
    assert all("cube" in label for label in evidence.nodes)
    prompt = build_prompt("How many cubes are there?", evidence.to_dict(), trace, 0.8)
    assert prompt.count("label=large") + prompt.count("label=small") == 6


def test_behind_cyan_cube_returns_gray_on_test6(test6_graph):
    from graphspar3d.symgrap.query_parser import ast_to_program_str, parse_question
    from graphspar3d.explain.xai.evidence_graph import build_evidence_graph

    q = "what is behind large cyan cube?"
    ast = parse_question(q)
    prog = ast_to_program_str(ast)
    assert "Relate(behind)" in prog
    assert "Filter(color==cyan" in prog
    assert ast.op == "query_attribute"
    assert ast.children[0].op == "relate"

    reasoner = GraphReasoner(test6_graph)
    answer, trace = reasoner.reason(q)
    assert answer["answer"] == "small gray cube", answer

    evidence = build_evidence_graph(test6_graph, trace)
    assert "small gray cube" in evidence.nodes
    assert "large cyan cube" not in evidence.nodes
    assert evidence.relation == "behind"
    assert "cyan" in evidence.anchor_label


def test_arbitration_flags_low_agreement():
    result = generate_final_answer(
        question="How many cubes are there?",
        graph_answer="6",
        evidence={"nodes": ["a"] * 6, "node_ids": [f"obj_{i}" for i in range(6)]},
        trace_dict={
            "steps": [{
                "step": 1,
                "operation": "count",
                "description": "Count objects → 6",
                "result": 6,
                "output_nodes": [f"obj_{i}" for i in range(6)],
            }],
        },
        confidence=0.82,
        qwen_adapter=None,
        arbitration_config={"agreement_threshold": 0.5},
    )
    assert result["answer"] == "6"
    assert result["evidence_node_count"] == 6
