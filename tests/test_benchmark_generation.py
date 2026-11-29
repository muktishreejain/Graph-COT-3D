"""CLEVR-SpatialOcc-10K generation: determinism, budget, and GT-graph consistency.

Needs the official CLEVR val scene file (skipped otherwise).
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.spatialocc_10k import CATEGORY_BUDGET, generate_scene_benchmark_questions
from graphspar3d.paths import PROJECT_ROOT
from graphspar3d.benchmark.spatial_ceiling import _run_program

SCENES = PROJECT_ROOT / "data" / "CLEVR_v1.0" / "scenes" / "CLEVR_val_scenes.json"


@pytest.fixture(scope="module")
def scenes():
    if not SCENES.is_file():
        pytest.skip(f"CLEVR scenes not found: {SCENES}")
    return json.loads(SCENES.read_text(encoding="utf-8"))["scenes"][:5]


def _generate(scene):
    return generate_scene_benchmark_questions(
        scene, image_filename=scene["image_filename"], image_index=scene["image_index"], split_key="clevr_val",
    )


def test_budget_matches_paper():
    assert CATEGORY_BUDGET == {
        "spatial_single_hop": 5, "spatial_multi_hop": 5,
        "occlusion_presence": 3, "occlusion_count": 3, "counterfactual_visibility": 4,
    }


def test_generation_is_deterministic(scenes):
    for scene in scenes:
        assert _generate(scene) == _generate(scene)


def test_each_image_respects_the_category_budget(scenes):
    for scene in scenes:
        counts = Counter(q["category"] for q in _generate(scene))
        assert all(counts[c] <= n for c, n in CATEGORY_BUDGET.items())
        assert sum(counts.values()) <= 20


def test_gt_answers_equal_program_execution_on_gt_graph(scenes):
    """The 100% GT-graph ceiling: every answer is the program's result on the GT scene graph."""
    for scene in scenes:
        gt_graph = build_gt_scene_graph(scene)
        for q in _generate(scene):
            pred = _run_program(gt_graph, q["program"])  # same execution + normalisation as the ceiling report
            assert answers_match(str(pred), str(q["answer"])), (q["qid"], q["question"], pred, q["answer"])
