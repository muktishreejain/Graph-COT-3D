"""Pipeline I/O: typed schemas and centralized output paths."""

from graphspar3d.pipeline_io.output_manager import OutputManager, StageDir
from graphspar3d.pipeline_io.schema import (
    AttributesPayload,
    EvidenceSubgraphPayload,
    FinalAnswerPayload,
    GraphCoTTracePayload,
    MasksPayload,
    ObjectRegistryPayload,
    Objects3DPayload,
    QwenIoPayload,
    ReasoningTracePayload,
    RunSummaryPayload,
    SceneGraphPayload,
)

__all__ = [
    "OutputManager",
    "StageDir",
    "AttributesPayload",
    "EvidenceSubgraphPayload",
    "FinalAnswerPayload",
    "GraphCoTTracePayload",
    "MasksPayload",
    "ObjectRegistryPayload",
    "Objects3DPayload",
    "ReasoningTracePayload",
    "QwenIoPayload",
    "RunSummaryPayload",
    "SceneGraphPayload",
]
