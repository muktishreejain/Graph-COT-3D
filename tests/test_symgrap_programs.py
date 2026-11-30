"""SymGrap program execution on a synthetic scene graph (no data or weights needed)."""

from __future__ import annotations

from graphspar3d.symgrap.clevr_gold_program import execute_clevr_gold_program
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.spatial_program import is_spatial_program
from tests.synthetic_scene import make_graph

# Benchmark (CLEVR-SpatialOcc-10K) format: arguments are encoded in the function name.
BENCH_COUNT_RIGHT_OF_RED_CUBE = [
    {"function": "scene", "inputs": []},
    {"function": "filter_red_cube", "inputs": [0]},
    {"function": "unique", "inputs": [1]},
    {"function": "relate_right_of", "inputs": [2]},
    {"function": "count", "inputs": [3]},
]

# Official CLEVR format: arguments are passed in value_inputs.
OFFICIAL_COUNT_YELLOW = [
    {"function": "scene", "inputs": [], "value_inputs": []},
    {"function": "filter_color", "inputs": [0], "value_inputs": ["yellow"]},
    {"function": "count", "inputs": [1], "value_inputs": []},
]

OFFICIAL_SAME_SIZE_AS_YELLOW_SPHERE = [
    {"function": "scene", "inputs": [], "value_inputs": []},
    {"function": "filter_color", "inputs": [0], "value_inputs": ["yellow"]},
    {"function": "filter_shape", "inputs": [1], "value_inputs": ["sphere"]},
    {"function": "unique", "inputs": [2], "value_inputs": []},
    {"function": "same_size", "inputs": [3], "value_inputs": []},
    {"function": "count", "inputs": [4], "value_inputs": []},
]


def test_benchmark_program_is_routed_to_spatial_interpreter():
    assert is_spatial_program(BENCH_COUNT_RIGHT_OF_RED_CUBE)


def test_official_clevr_program_is_not_routed_to_spatial_interpreter():
    assert not is_spatial_program(OFFICIAL_COUNT_YELLOW)


def test_benchmark_program_counts_objects_right_of_anchor():
    # red cube is the left-most object (x = -0.30): the other three are right of it
    assert str(execute_clevr_gold_program(make_graph(), BENCH_COUNT_RIGHT_OF_RED_CUBE)) == "3"


def test_official_clevr_filter_count():
    assert str(execute_clevr_gold_program(make_graph(), OFFICIAL_COUNT_YELLOW)) == "2"


def test_official_clevr_same_size_excludes_anchor():
    # small yellow sphere; the only other small object is the small yellow cube
    assert str(execute_clevr_gold_program(make_graph(), OFFICIAL_SAME_SIZE_AS_YELLOW_SPHERE)) == "1"


def test_reasoner_returns_trace_for_gold_program():
    answer, trace = GraphReasoner(make_graph()).reason(
        "How many objects are right of the red cube?", gold_program=BENCH_COUNT_RIGHT_OF_RED_CUBE,
    )
    assert str(answer["answer"]) == "3"
    assert trace.get("steps"), "gold-program execution must record an ordered trace"
