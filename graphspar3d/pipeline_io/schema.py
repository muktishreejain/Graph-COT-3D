"""Typed dataclass schemas for pipeline JSON artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _to_dict(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, list):
        return [_to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


@dataclass
class MaskRecord:
    id: str
    bbox: List[float]
    area: int
    sam_score: float
    mask_path: str = ""
    crop_path: str = ""
    mask_area: int = 0
    label: str = "object"


@dataclass
class MasksPayload:
    image_path: str
    image_size: List[int]
    discovery: str
    masks: List[MaskRecord]
    num_masks: int = 0
    timestamp: str = ""

    def to_dict(self) -> dict:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "MasksPayload":
        masks = [MaskRecord(**m) if isinstance(m, dict) else m for m in data.get("masks", [])]
        return cls(
            image_path=data["image_path"],
            image_size=data["image_size"],
            discovery=data.get("discovery", "sam2_amg"),
            masks=masks,
            num_masks=data.get("num_masks", len(masks)),
            timestamp=data.get("timestamp", ""),
        )


@dataclass
class AttributeRecord:
    id: str
    object_name: str
    color: str
    shape: str
    material: str
    size: str
    shape_confidence: float = 0.0
    shape_source: str = "dinov2"
    confidence: Dict[str, float] = field(default_factory=dict)
    shape_probabilities: Optional[Dict[str, float]] = None


@dataclass
class AttributesPayload:
    image_path: str
    objects: List[AttributeRecord]
    num_objects: int = 0
    backend: str = "dinov2"
    timestamp: str = ""

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class Object3DRecord:
    id: str
    centroid: List[float]
    extent: List[float]
    visibility: float
    num_points: int = 0
    label: str = ""


@dataclass
class Objects3DPayload:
    image_path: str
    point_map_shape: List[int]
    objects: Dict[str, dict]
    num_objects: int = 0
    timestamp: str = ""

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class ObjectRegistryPayload:
    num_objects: int
    objects: Dict[str, dict]

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class SceneGraphNode:
    id: str
    label: str
    color: str = "unknown"
    shape: str = "unknown"
    material: str = "unknown"


@dataclass
class SceneGraphEdge:
    source: str
    target: str
    relation: str
    confidence: float = 0.0


@dataclass
class SceneGraphPayload:
    image_path: str
    nodes: List[dict]
    edges: List[dict]
    num_nodes: int = 0
    num_edges: int = 0
    graph_image: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class ReasoningStep:
    step: int
    operation: str
    description: str
    input_nodes: List[str] = field(default_factory=list)
    output_nodes: List[str] = field(default_factory=list)
    result: Any = None


@dataclass
class ReasoningTracePayload:
    question: str
    num_steps: int
    steps: List[dict]

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class EvidenceSubgraphPayload:
    node_ids: List[str]
    nodes: List[str]
    edges: List[str]
    edge_triples: List[List[str]]
    method: str = "trace_guided"
    question: str = ""

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class GraphCoTTracePayload:
    question: str
    num_steps: int
    steps: List[dict]
    final_answer: Any = None
    summary: str = ""

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class FinalAnswerPayload:
    answer: str
    confidence: float
    explanation: str
    graph_grounded: bool = True
    llm_used: bool = False
    prompt: str = ""
    qwen_response: str = ""
    llm_error: Optional[str] = None

    def to_dict(self) -> dict:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FinalAnswerPayload":
        return cls(
            answer=str(data.get("answer", "")),
            confidence=float(data.get("confidence", 0.5)),
            explanation=str(data.get("explanation", "")),
            graph_grounded=bool(data.get("graph_grounded", True)),
            llm_used=bool(data.get("llm_used", False)),
            prompt=str(data.get("prompt", "")),
            qwen_response=str(data.get("qwen_response", "")),
            llm_error=data.get("llm_error"),
        )


@dataclass
class QwenIoPayload:
    prompt: str
    response: str
    llm_used: bool = False
    llm_error: Optional[str] = None
    graph_grounded: bool = True
    confidence: Optional[float] = None
    statistics: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _to_dict(self)


@dataclass
class RunSummaryPayload:
    """Top-level run manifest: {meta, stages, runtime, checkpoints, phases}."""
    run_dir: str
    image: str = ""
    device: str = "cuda"
    success: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)
    stages: Dict[str, Any] = field(default_factory=dict)
    runtime: Dict[str, Any] = field(default_factory=dict)
    checkpoints: Dict[str, Any] = field(default_factory=dict)
    phases: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _to_dict(self)
