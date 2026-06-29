"""Tests for CLEVR-style query parser."""

from __future__ import annotations

import bootstrap  # noqa: F401

from reasoning.query_parser import parse_question


def test_what_is_behind_object():
    from reasoning.query_parser import ast_to_program_str
    ast = parse_question("what is behind large purple cube")
    assert ast.op == "query_attribute"
    assert ast.children[0].op == "relate"
    assert ast.children[0].params["relation"] == "behind"
    assert "Relate(behind)" in ast_to_program_str(ast)
    assert ast.children[0].children[0].params["color"] == "purple"


def test_what_is_behind_the_object():
    ast = parse_question("What is behind the large purple cube?")
    assert ast.op == "query_attribute"
    assert ast.children[0].op == "relate"
    assert ast.children[0].params["relation"] == "behind"


def test_what_color_is_behind():
    ast = parse_question("what color is behind the red cylinder")
    assert ast.op == "query_attribute"
    assert ast.params["attribute"] == "color"
