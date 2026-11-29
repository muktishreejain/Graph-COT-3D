"""Unit tests for Phase 2 query parser and graph executor."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from graphspar3d.symgrap.graph_executor import GraphExecutor
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.symgrap.query_parser import parse_question
from graphspar3d.symgrap.reasoning_trace import ReasoningTrace


SCENE_GRAPH_PATH = Path(__file__).resolve().parents[1] / "outputs" / "run_20260606_155921" / "05_scene_graph" / "scene_graph.json"


class TestQueryParser(unittest.TestCase):
    def test_count_query(self) -> None:
        ast = parse_question("How many purple spheres are there?")
        self.assertEqual(ast.op, "count")

    def test_exist_query(self) -> None:
        ast = parse_question("Are there any cyan cubes?")
        self.assertEqual(ast.op, "exist")

    def test_attribute_query(self) -> None:
        ast = parse_question("What color is the large purple sphere?")
        self.assertEqual(ast.op, "query_attribute")
        self.assertEqual(ast.params["attribute"], "color")

    def test_relation_query(self) -> None:
        ast = parse_question("What color is the cube behind the red cylinder?")
        self.assertEqual(ast.children[0].op, "relate")


@unittest.skipUnless(SCENE_GRAPH_PATH.exists(), "scene graph not available")
class TestGraphReasoner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(SCENE_GRAPH_PATH) as f:
            cls.graph = json.load(f)

    def test_reasoning_produces_trace(self) -> None:
        reasoner = GraphReasoner(self.graph)
        answer, trace = reasoner.reason("How many objects are there?")
        self.assertIn("answer", answer)
        self.assertGreater(trace["num_steps"], 0)

    def test_executor_filter(self) -> None:
        trace = ReasoningTrace("test")
        executor = GraphExecutor(self.graph, trace=trace)
        ast = parse_question("How many purple spheres are there?")
        result = executor.execute(ast)
        self.assertIsInstance(result, int)


if __name__ == "__main__":
    unittest.main()
