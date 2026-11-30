"""Regression tests for CLEVR compiler patterns using clevr_results.json failures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.query_parser import ast_to_program_str, parse_question

CLEVR_RESULTS = Path(__file__).resolve().parents[1] / "outputs" / "clevr_test" / "clevr_results.json"
SCENE_GRAPHS = Path(__file__).resolve().parents[1] / "outputs" / "clevr_test"


def _load_failures(limit: int = 30) -> list[dict]:
    if not CLEVR_RESULTS.exists():
        pytest.skip(f"missing {CLEVR_RESULTS}")
    rows = json.loads(CLEVR_RESULTS.read_text(encoding="utf-8"))
    fails = [r for r in rows if r.get("correct") is False]
    return fails[:limit]


def _scene_graph_for(image_id: str) -> dict | None:
    sg = SCENE_GRAPHS / image_id / "scene_graph.json"
    if not sg.exists():
        return None
    return json.loads(sg.read_text(encoding="utf-8"))


# ── Compiler structure tests (no scene graph required) ─────────────────────

CLEVR_COMPILER_CASES = [
    (
        "Are there any other things that are the same shape as the big metallic object?",
        "Exist[SameShape(exclude_anchor)",
        "no",
        None,
    ),
    (
        "Is there a big brown object of the same shape as the green thing?",
        "Exist[And(",
        "yes",
        None,
    ),
    (
        "What number of other objects are the same size as the purple shiny object?",
        "Count[SameSize(exclude_anchor)",
        "2",
        None,
    ),
    (
        "There is a small gray block; are there any spheres to the left of it?",
        "Exist[Relate(left_of)",
        "yes",
        None,
    ),
    (
        "What is the thing in front of the small metallic object made of?",
        "QueryAttribute(material)",
        "rubber",
        None,
    ),
    (
        "Is the purple thing the same shape as the large gray rubber thing?",
        "SameShape[",
        "no",
        None,
    ),
    (
        "Is the material of the yellow block the same as the yellow cylinder?",
        "SameMaterial[",
        None,
        None,
    ),
    (
        "How many objects are either metal things behind the small green rubber cylinder or small green rubber objects?",
        "Count[Or(",
        "2",
        None,
    ),
    (
        "Is the color of the big matte object the same as the large metal cube?",
        "SameColor[",
        None,
        None,
    ),
    (
        "Does the green rubber object have the same shape as the gray thing that is on the right side of the big purple object?",
        "SameShape[",
        "no",
        None,
    ),
]


@pytest.mark.parametrize("question,program_fragment,ground_truth,_", CLEVR_COMPILER_CASES)
def test_clevr_compiler_program_structure(question, program_fragment, ground_truth, _):
    ast = parse_question(question)
    prog = ast_to_program_str(ast)
    report = ast.params.get("_compile_report")
    assert report is not None
    assert not report.program_incomplete, f"incomplete={report.unconsumed_tokens} prog={prog}"
    assert program_fragment in prog, f"expected {program_fragment!r} in {prog!r}"


@pytest.mark.parametrize("question,program_fragment,ground_truth,_", CLEVR_COMPILER_CASES)
def test_clevr_end_to_end_when_scene_available(question, program_fragment, ground_truth, _):
    if ground_truth is None:
        pytest.skip("no ground truth for structure-only case")
    fails = _load_failures(100)
    row = next((r for r in fails if r["question"] == question), None)
    if row is None:
        rows = json.loads(CLEVR_RESULTS.read_text(encoding="utf-8"))
        row = next((r for r in rows if r["question"] == question), None)
    if row is None:
        pytest.skip("question not in clevr_results")
    sg = _scene_graph_for(row["image_id"])
    if sg is None:
        pytest.skip(f"no scene graph for {row['image_id']}")

    old_prog = row.get("compiled_program", "")
    ast = parse_question(question)
    new_prog = ast_to_program_str(ast)
    reasoner = GraphReasoner(sg)
    answer, trace = reasoner.reason(question)
    pred = answer["answer"]

    print(f"\nQ: {question}")
    print(f"OLD: {old_prog[:120]}")
    print(f"NEW: {new_prog[:120]}")
    print(f"GT:  {ground_truth}  PRED: {pred}")

    assert "cannot compile" not in pred
    assert program_fragment in new_prog


def test_compiler_coverage_improved():
    """At least 70% of clevr_results questions compile completely."""
    if not CLEVR_RESULTS.exists():
        pytest.skip("missing clevr results")
    rows = json.loads(CLEVR_RESULTS.read_text(encoding="utf-8"))
    complete = 0
    for r in rows:
        ast = parse_question(r["question"])
        rep = ast.params.get("_compile_report")
        if rep and not rep.program_incomplete:
            complete += 1
    ratio = complete / max(len(rows), 1)
    assert ratio >= 0.70, f"coverage {ratio:.1%} below 70%"


def test_relate_traversal_ops_exist():
    from graphspar3d.symgrap.graph_executor import GraphExecutor
    from graphspar3d.symgrap.query_parser import QueryNode

    for rel in ("front_of", "behind", "left_of", "right_of"):
        ast = QueryNode(
            op="relate",
            params={"relation": rel, "query_mode": True},
            children=[
                QueryNode(op="filter", params={"color": "red"}),
                QueryNode(op="filter", params={}),
            ],
        )
        prog = ast_to_program_str(ast)
        assert f"Relate({rel})" in prog
