"""Explicit reasoning trace recording for graph-grounded QA."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ReasoningStep:
    step: int
    operation: str
    description: str
    input_nodes: List[str] = field(default_factory=list)
    output_nodes: List[str] = field(default_factory=list)
    result: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReasoningTrace:
    """Append-only trace of graph-grounded reasoning steps."""

    def __init__(self, question: str):
        self.question = question
        self.steps: List[ReasoningStep] = []
        self._counter = 0

    def add(
        self,
        operation: str,
        description: str,
        input_nodes: Optional[List[str]] = None,
        output_nodes: Optional[List[str]] = None,
        result: Any = None,
        **metadata: Any,
    ) -> ReasoningStep:
        self._counter += 1
        step = ReasoningStep(
            step=self._counter,
            operation=operation,
            description=description,
            input_nodes=list(input_nodes or []),
            output_nodes=list(output_nodes or []),
            result=result,
            metadata=metadata,
        )
        self.steps.append(step)
        return step

    def to_dict(self) -> dict:
        relation_ctx = {}
        for s in reversed(self.steps):
            if s.metadata.get("query_relation"):
                relation_ctx = {
                    "query_object": s.metadata.get("query_object"),
                    "query_relation": s.metadata.get("query_relation"),
                    "resolved_node": s.metadata.get("resolved_node"),
                    "matched_edges": s.metadata.get("matched_edges", []),
                    "returned_nodes": s.metadata.get("returned_nodes", []),
                }
                break
        payload = {
            "question": self.question,
            "num_steps": len(self.steps),
            "steps": [asdict(s) for s in self.steps],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if relation_ctx:
            payload["relation_traversal"] = relation_ctx
        return payload

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @property
    def node_ids_used(self) -> List[str]:
        seen: List[str] = []
        for s in self.steps:
            for nid in s.input_nodes + s.output_nodes:
                if nid not in seen:
                    seen.append(nid)
        return seen

    @property
    def edge_keys_used(self) -> List[tuple]:
        keys: List[tuple] = []
        for s in self.steps:
            for key in s.metadata.get("edges", []):
                tup = tuple(key)
                if tup not in keys:
                    keys.append(tup)
        return keys
