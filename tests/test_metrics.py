"""Evaluation metrics: answer matching and node matching for recall / precision."""

from __future__ import annotations

import pytest

from graphspar3d.benchmark.answer_matcher import answers_match, normalize_answer
from graphspar3d.benchmark.node_recall import _MATCH_DIST_PX, _match_objects


@pytest.mark.parametrize("pred,gt,ok", [
    ("3", "3", True),
    ("3", "4", False),
    ("Yes", "yes", True),
    ("no", "yes", False),
    ("grey cube", "gray cube", True),                       # synonym normalisation
    ("red cube; blue sphere", "blue sphere; red cube", True),  # lenient, order-insensitive list
    ("red cube", "red cube; blue sphere", False),
    ("anything", "", False),
])
def test_answers_match(pred, gt, ok):
    assert answers_match(pred, gt) is ok


def test_normalize_answer_strips_punctuation_and_case():
    assert normalize_answer("  Two? ") == "two"


def test_match_threshold_is_28_px():
    assert _MATCH_DIST_PX == 28.0


def test_greedy_one_to_one_matching():
    pred = [("p0", 100.0, 100.0), ("p1", 103.0, 100.0), ("p2", 400.0, 300.0)]
    gt = [(0, 101.0, 100.0), (1, 250.0, 200.0)]
    tp, fp, fn, matches = _match_objects(pred, gt)
    # p0 takes gt 0; p1 is a duplicate (gt 0 already used); p2 is too far from gt 1
    assert (tp, fp, fn) == (1, 2, 1)
    assert matches[0]["pred_id"] == "p0" and matches[0]["gt_index"] == 0


def test_match_respects_distance_threshold():
    tp, _, _, _ = _match_objects([("p", 0.0, 0.0)], [(0, 27.9, 0.0)])
    assert tp == 1
    tp, _, _, _ = _match_objects([("p", 0.0, 0.0)], [(0, 28.1, 0.0)])
    assert tp == 0
