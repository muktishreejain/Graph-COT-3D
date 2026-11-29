"""Regression tests R1–R8 for compositional reasoning on test6 scene graph."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphspar3d.explain.counterfactual.node_removal import remove_node
from graphspar3d.symgrap.graph_executor import GraphExecutor
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.query_parser import (
    _ast_has_relational_op,
    _split_conjunctive_relation_clauses,
    ast_to_program_str,
    parse_question,
    validate_program_completeness,
)
from graphspar3d.symgrap.reasoning_trace import ReasoningTrace

TEST6_SCENE = Path(__file__).resolve().parents[1] / "outputs" / "run_20260612_172221" / "05_scene_graph" / "scene_graph.json"


@pytest.fixture
def test6_graph():
    if not TEST6_SCENE.exists():
        pytest.skip(f"scene graph not found: {TEST6_SCENE}")
    with open(TEST6_SCENE, encoding="utf-8") as f:
        return json.load(f)


def test_r1_behind_large_cyan_cube(test6_graph):
    """R1: Relate(behind)[Filter(large,cyan,cube)] → small gray cube."""
    q = "what is behind large cyan cube?"
    ast = parse_question(q)
    assert "Relate(behind)" in ast_to_program_str(ast)
    reasoner = GraphReasoner(test6_graph)
    answer, trace = reasoner.reason(q)
    assert answer["answer"] == "small gray cube"
    assert "large cyan cube" not in answer["answer"]


def test_r2_shape_counts(test6_graph):
    """R2: cubes=6, spheres=3, cylinders=1."""
    reasoner = GraphReasoner(test6_graph)
    for q, expected in (
        ("How many cubes are there?", "6"),
        ("How many spheres are there?", "3"),
        ("How many cylinders are there?", "1"),
    ):
        answer, _ = reasoner.reason(q)
        assert answer["answer"] == expected, q


def test_r3_cubes_behind_large_blue_cube(test6_graph):
    """R3: relation+count behind large blue cube."""
    q = "how many cubes are behind the large blue cube?"
    ast = parse_question(q)
    assert "Relate(behind)" in ast_to_program_str(ast)
    reasoner = GraphReasoner(test6_graph)
    answer, trace = reasoner.reason(q)
    assert answer["answer"].isdigit()
    assert int(answer["answer"]) >= 0


def test_r4_large_cube_ambiguity(test6_graph):
    """R4: 'what color is the large cube' flags ambiguous_referent."""
    q = "what color is the large cube?"
    ast = parse_question(q)
    assert "Unique" in ast_to_program_str(ast)
    reasoner = GraphReasoner(test6_graph)
    answer, trace = reasoner.reason(q)
    assert trace.get("ambiguous_referent") is True
    assert answer.get("ambiguous_referent") is True
    assert len(trace.get("ambiguous_candidates", [])) >= 2


def test_r5_color_behind_green_cube(test6_graph):
    """R5: multi-hop attribute behind green cube."""
    q = "what color is the object behind the green cube?"
    ast = parse_question(q)
    prog = ast_to_program_str(ast)
    assert "Relate(behind)" in prog
    reasoner = GraphReasoner(test6_graph)
    answer, _ = reasoner.reason(q)
    assert answer["answer"] not in ("none", "green", "cannot compile")
    assert answer["answer"] in ("blue", "gray", "cyan", "purple", "red", "yellow", "brown")


def test_r6_counterfactual_rightmost(test6_graph):
    """R6: removing purple sphere changes rightmost object."""
    from graphspar3d.core.scene_graph_io import build_node_index, node_label

    q = "if the purple sphere disappeared, what becomes the rightmost object?"
    ast = parse_question(q)
    assert ast.op == "counterfactual"
    reasoner = GraphReasoner(test6_graph)
    answer, _ = reasoner.reason(q)
    assert answer["answer"] != "none"

    idx = build_node_index(test6_graph)
    purple = [nid for nid, n in idx.items() if n.get("color") == "purple" and n.get("shape") == "sphere"]
    assert purple
    cf = remove_node(test6_graph, purple[0])
    cf_idx = build_node_index(cf)
    expected = node_label(cf_idx[max(cf_idx, key=lambda n: float(cf_idx[n]["centroid"][0]))])
    assert answer["answer"] == expected


def test_r7_completeness_requires_relate(test6_graph):
    """R7: relational questions must compile Relate or abstain."""
    relational_q = "what is behind the large blue cube?"
    ast = parse_question(relational_q)
    report = validate_program_completeness(relational_q, ast)
    assert _ast_has_relational_op(ast)
    assert report.program_incomplete is False

    broken = parse_question("what is the large blue cube behind something")
    report_b = validate_program_completeness("what is the large blue cube behind something", broken)
    if not _ast_has_relational_op(broken):
        assert report_b.program_incomplete is True


def test_conjunctive_behind_left_and_front(test6_graph):
    """Graph-CoT: behind object left of red sphere AND in front of green cube."""
    q = (
        "What is behind the object that is left of the large red sphere "
        "and in front of the large green cube?"
    )
    expected = {"large blue cube", "large cyan cube", "large green sphere"}
    forbidden = {"large red sphere", "small gray cube"}

    clauses = _split_conjunctive_relation_clauses(
        "left of the large red sphere and in front of the large green cube"
    )
    assert len(clauses) == 2
    assert clauses[0][0] == "left_of"
    assert clauses[1][0] == "front_of"

    ast = parse_question(q)
    prog = ast_to_program_str(ast)
    assert "And(" in prog
    assert "Relate(left_of)" in prog
    assert "Relate(front_of)" in prog
    assert "Relate(behind)" in prog
    assert "color==red" in prog
    assert "color==green" in prog

    report = validate_program_completeness(q, ast)
    assert report.program_incomplete is False
    assert report.unconsumed_tokens == []

    reasoner = GraphReasoner(test6_graph)
    answer, trace = reasoner.reason(q)
    assert trace["program_incomplete"] is False
    assert answer["answer"] != "cannot compile"

    labels = {s.strip() for s in answer["answer"].split(",")}
    assert forbidden.isdisjoint(labels), f"anchor/intermediate leak: {labels & forbidden}"
    assert labels == expected, labels

    assert "intersection" in trace
    assert "final_answer_nodes" in trace
    assert forbidden.isdisjoint(set(trace["final_answer_nodes"]))
    and_steps = [s for s in trace["steps"] if s["operation"] == "and"]
    assert len(and_steps) == 1
    assert len(and_steps[0]["output_nodes"]) == 4
    front_steps = [s for s in trace["steps"] if s["operation"] == "front_of"]
    assert len(front_steps) == 1


def test_conjunctive_patterns_compile():
    cases = [
        (
            "what is behind the object that is left of the red sphere and in front of the green cube",
            ("left_of", "front_of", "behind"),
        ),
        (
            "what is behind the object that is behind the blue cube and right of the cyan cylinder",
            ("behind", "right_of", "behind"),
        ),
        (
            "what is left of the object that is left of the red sphere and behind the green cube",
            ("left_of", "behind", "left_of"),
        ),
        (
            "what is in front of the object that is in front of the blue cube and right of the red sphere",
            ("front_of", "right_of", "front_of"),
        ),
    ]
    for q, expected_rels in cases:
        ast = parse_question(q)
        prog = ast_to_program_str(ast)
        report = validate_program_completeness(q, ast)
        for rel in set(expected_rels):
            assert f"Relate({rel})" in prog, f"missing Relate({rel}) in {prog}"
        assert report.program_incomplete is False, q
        assert report.unconsumed_tokens == [], q


def test_incomplete_program_refuses_execution(test6_graph):
    """Unconsumed relation → program_incomplete and execution refused."""
    from unittest.mock import patch

    from graphspar3d.symgrap.query_parser import QueryNode

    q = "what is behind the large blue cube"
    bad_ast = QueryNode(
        op="query_attribute",
        params={"attribute": "label"},
        children=[QueryNode(op="filter", params={"color": "blue", "shape": "cube"})],
    )
    report = validate_program_completeness(q, bad_ast)
    assert report.program_incomplete is True
    assert "behind" in report.unconsumed_tokens
    bad_ast.params["program_incomplete"] = True
    bad_ast.params["_compile_report"] = report

    with patch("graphspar3d.symgrap.graph_reasoner.parse_question", return_value=bad_ast):
        answer, trace = GraphReasoner(test6_graph).reason(q)
    assert answer["answer"] == "cannot compile"
    assert trace["program_incomplete"] is True
    assert trace["num_steps"] == 0


def test_r8_minimal_referring_expr_isolates(test6_graph):
    """R8: MinimalReferringExpr re-filters to exactly one node."""
    from graphspar3d.core.scene_graph_io import build_node_index, filter_nodes, get_attribute
    from graphspar3d.symgrap.query_parser import QueryNode

    trace = ReasoningTrace("minimal RE")
    ex = GraphExecutor(test6_graph, trace=trace)
    table = ex._minimal_referring_all(QueryNode(op="minimal_referring_all"))
    idx = build_node_index(test6_graph)
    for nid, info in table.items():
        attrs = info["minimal_attributes"]
        if not attrs:
            continue
        nd = idx[nid]
        preds = {k: get_attribute(nd, k) for k in attrs}
        matched = filter_nodes(test6_graph, preds)
        assert matched == {nid}, f"{info['label']} preds={preds} matched={matched}"
