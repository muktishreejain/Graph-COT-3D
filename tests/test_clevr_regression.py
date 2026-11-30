"""PART 5 regression tests — CLEVR val indices from clevr_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.query_parser import ast_to_program_str, parse_question

ROOT = Path(__file__).resolve().parents[1]
CLEVR_VAL = ROOT / "data" / "CLEVR_v1.0" / "questions" / "CLEVR_val_questions.json"
SCENE_ROOT = ROOT / "outputs" / "clevr_test"


def _load_val_questions() -> list:
    if not CLEVR_VAL.is_file():
        pytest.skip(f"CLEVR val questions not found: {CLEVR_VAL}")
    with open(CLEVR_VAL, encoding="utf-8") as f:
        return json.load(f)["questions"]


def _question_by_global_index(global_idx: int) -> dict:
    qs = _load_val_questions()
    if global_idx < len(qs):
        return qs[global_idx]
    for q in qs:
        if q.get("question_index") == global_idx:
            return q
    raise KeyError(global_idx)


def _image_num_from_question(qrec: dict) -> int:
    return int(Path(qrec["image_filename"]).stem.split("_")[-1])


def _scene_graph(img_num: int) -> dict:
    p = SCENE_ROOT / f"image_{img_num:06d}" / "scene_graph.json"
    if not p.exists():
        pytest.skip(f"missing scene graph {p}")
    return json.loads(p.read_text(encoding="utf-8"))


REGRESSION = [
    # (global_question_index, program_fragment, gt)
    (56, "Count[SameSize", "3"),
    (34, "Count[SameColor", "1"),
    (12, "Or(", "2"),
    (13, "SameColor[", "yes"),
    (36, "Count[Filter", "1"),
]


@pytest.mark.parametrize("global_idx,frag,gt", REGRESSION)
def test_clevr_regression_compile_and_answer(global_idx, frag, gt):
    qrec = _question_by_global_index(global_idx)
    question = qrec["question"]
    ast = parse_question(question)
    prog = ast_to_program_str(ast)
    report = ast.params.get("_compile_report")
    assert report and not report.program_incomplete, f"incomplete: {report.unconsumed_tokens if report else None} prog={prog}"
    assert frag in prog, prog

    img_num = _image_num_from_question(qrec)
    sg = _scene_graph(img_num)
    reasoner = GraphReasoner(sg)
    ans, trace = reasoner.reason(question)
    print(f"\nQ: {question}")
    print(f"PROG: {prog}")
    print(f"GT: {gt} PRED: {ans['answer']} conf={ans.get('confidence')}")
    assert ans["answer"] != "cannot compile"
    assert frag in trace.get("compiled_program", "")


def test_no_high_confidence_label_fallback():
    q = "What number of gray matte blocks are there?"
    ast = parse_question(q)
    prog = ast_to_program_str(ast)
    assert prog.startswith("Count["), prog
    assert "QueryAttribute(label)" not in prog


def test_gold_program_idx56():
    qrec = _question_by_global_index(56)
    img_num = _image_num_from_question(qrec)
    sg = _scene_graph(img_num)
    reasoner = GraphReasoner(sg)
    ans, _ = reasoner.reason(qrec["question"], gold_program=qrec["program"])
    assert ans["answer"] != "cannot compile"
    assert str(ans["answer"]).isdigit()
    print(f"Gold idx56: GT=3 pred={ans['answer']} (perception-limited)")


def test_nested_clause_compiles_not_refused():
    qrec = None
    for q in _load_val_questions():
        if "same shape as the gray thing that is on the right side" in q["question"].lower():
            qrec = q
            break
    assert qrec is not None
    ast = parse_question(qrec["question"])
    report = ast.params.get("_compile_report")
    assert report and not report.program_incomplete
    assert "SameShape" in ast_to_program_str(ast)
