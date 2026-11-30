"""Centralized output path registry and writers for pipeline runs."""

from __future__ import annotations

import json
import logging
import time
import traceback
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Union

logger = logging.getLogger(__name__)

JsonLike = Union[dict, Mapping[str, Any], Any]


class StageDir(str, Enum):
    """Canonical stage subdirectories under a run folder."""

    MASKS = "01_masks"
    ATTRIBUTES = "02_attributes"
    GEOMETRY = "03_geometry"
    OBJECT_REGISTRY = "04_object_registry"
    SCENE_GRAPH = "05_scene_graph"
    REASONING = "06_reasoning"
    COUNTERFACTUAL = "07_counterfactual"
    GRAPH_COT = "08_graph_cot"
    QWEN = "09_qwen"


STAGE_DIRS: tuple[str, ...] = tuple(s.value for s in StageDir)


def _deep_merge(base: dict, patch: dict) -> dict:
    """Recursively merge patch into base."""
    for key, val in patch.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


class OutputManager:
    """
    Owns every output path for a single pipeline run.

    No stage should hardcode paths — resolve artifacts via this class.
    """

    def __init__(self, run_dir: Path, timestamp: Optional[str] = None):
        self.run_dir = Path(run_dir).resolve()
        self.timestamp = timestamp or time.strftime("%Y%m%d_%H%M%S")
        self._ensure_layout()

    @classmethod
    def create(cls, output_base: Path, timestamp: Optional[str] = None) -> "OutputManager":
        ts = timestamp or time.strftime("%Y%m%d_%H%M%S")
        run_dir = Path(output_base) / f"run_{ts}"
        return cls(run_dir, timestamp=ts)

    @classmethod
    def open_run(cls, run_dir: Path) -> "OutputManager":
        """Attach to an existing run directory (Phases 2–5 continuation)."""
        run_dir = Path(run_dir)
        name = run_dir.name
        ts = name.removeprefix("run_") if name.startswith("run_") else time.strftime("%Y%m%d_%H%M%S")
        return cls(run_dir, timestamp=ts)

    def _ensure_layout(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for stage in STAGE_DIRS:
            (self.run_dir / stage).mkdir(parents=True, exist_ok=True)
        (self.run_dir / StageDir.MASKS.value / "masks").mkdir(parents=True, exist_ok=True)
        (self.run_dir / StageDir.MASKS.value / "masks" / "crops").mkdir(parents=True, exist_ok=True)

    def stage(self, stage: StageDir | str) -> Path:
        name = stage.value if isinstance(stage, StageDir) else stage
        return self.run_dir / name

    # ── Run-level artifacts ───────────────────────────────────────────────────

    @property
    def run_summary_json(self) -> Path:
        return self.run_dir / "run_summary.json"

    @property
    def pipeline_summary_json(self) -> Path:
        return self.run_dir / "pipeline_summary.json"

    @property
    def final_objects_json(self) -> Path:
        return self.run_dir / "final_objects.json"

    @property
    def memory_report_json(self) -> Path:
        return self.run_dir / "memory_report.json"

    @property
    def run_failure_json(self) -> Path:
        return self.run_dir / "run_failure.json"

    @property
    def confidence_calibration_json(self) -> Path:
        return self.run_dir / "confidence_calibration.json"

    # ── Stage 01: masks ─────────────────────────────────────────────────────

    @property
    def masks_dir(self) -> Path:
        return self.stage(StageDir.MASKS)

    @property
    def masks_json(self) -> Path:
        return self.masks_dir / "masks.json"

    @property
    def mask_overlay_png(self) -> Path:
        return self.masks_dir / "mask_overlay.png"

    @property
    def masks_binary_dir(self) -> Path:
        return self.masks_dir / "masks"

    @property
    def masks_crops_dir(self) -> Path:
        return self.masks_binary_dir / "crops"

    # ── Stage 02: attributes ────────────────────────────────────────────────

    @property
    def attributes_dir(self) -> Path:
        return self.stage(StageDir.ATTRIBUTES)

    @property
    def attributes_json(self) -> Path:
        return self.attributes_dir / "attributes.json"

    @property
    def attribute_overlay_png(self) -> Path:
        return self.attributes_dir / "attribute_overlay.png"

    @property
    def shape_debug_json(self) -> Path:
        return self.attributes_dir / "shape_debug.json"

    # ── Stage 03: geometry ──────────────────────────────────────────────────

    @property
    def geometry_dir(self) -> Path:
        return self.stage(StageDir.GEOMETRY)

    @property
    def objects_3d_json(self) -> Path:
        return self.geometry_dir / "objects_3d.json"

    @property
    def point_map_npz(self) -> Path:
        return self.geometry_dir / "point_map.npz"

    @property
    def vggt_meta_json(self) -> Path:
        return self.geometry_dir / "vggt_meta.json"

    @property
    def point_map_vis_png(self) -> Path:
        return self.geometry_dir / "point_map_vis.png"

    @property
    def geometry_overlay_png(self) -> Path:
        return self.geometry_dir / "geometry_overlay.png"

    # ── Stage 04: object registry ───────────────────────────────────────────

    @property
    def object_registry_dir(self) -> Path:
        return self.stage(StageDir.OBJECT_REGISTRY)

    @property
    def object_registry_json(self) -> Path:
        return self.object_registry_dir / "object_registry.json"

    # ── Stage 05: scene graph ───────────────────────────────────────────────

    @property
    def scene_graph_dir(self) -> Path:
        return self.stage(StageDir.SCENE_GRAPH)

    @property
    def scene_graph_json(self) -> Path:
        return self.scene_graph_dir / "scene_graph.json"

    @property
    def scene_graph_png(self) -> Path:
        return self.scene_graph_dir / "scene_graph.png"

    def scene_graph_3d_png(self, view: str = "isometric") -> Path:
        if view in ("", "hero", "default"):
            return self.scene_graph_dir / "scene_graph_3d.png"
        return self.scene_graph_dir / f"scene_graph_3d_{view}.png"

    # ── Stage 06: reasoning ───────────────────────────────────────────────

    @property
    def reasoning_dir(self) -> Path:
        return self.stage(StageDir.REASONING)

    @property
    def reasoning_trace_json(self) -> Path:
        return self.reasoning_dir / "reasoning_trace.json"

    @property
    def evidence_subgraph_json(self) -> Path:
        return self.reasoning_dir / "evidence_subgraph.json"

    @property
    def xai_metrics_json(self) -> Path:
        return self.reasoning_dir / "xai_metrics.json"

    @property
    def evidence_graph_png(self) -> Path:
        return self.reasoning_dir / "evidence_graph.png"

    @property
    def highlighted_scene_graph_png(self) -> Path:
        return self.reasoning_dir / "highlighted_scene_graph.png"

    @property
    def reasoning_graph_png(self) -> Path:
        return self.reasoning_dir / "reasoning_graph.png"

    # ── Stage 07: counterfactual ────────────────────────────────────────────

    @property
    def counterfactual_dir(self) -> Path:
        return self.stage(StageDir.COUNTERFACTUAL)

    @property
    def counterfactual_report_json(self) -> Path:
        return self.counterfactual_dir / "counterfactual_report.json"

    @property
    def causal_importance_png(self) -> Path:
        return self.counterfactual_dir / "causal_importance.png"

    # ── Stage 08: graph-CoT ─────────────────────────────────────────────────

    @property
    def graph_cot_dir(self) -> Path:
        return self.stage(StageDir.GRAPH_COT)

    @property
    def graph_cot_trace_json(self) -> Path:
        return self.graph_cot_dir / "graph_cot_trace.json"

    @property
    def graph_cot_json(self) -> Path:
        """Canonical graph-CoT artifact (alias of graph_cot_trace.json)."""
        return self.graph_cot_dir / "graph_cot.json"

    def phase_error_json(self, stage: StageDir | str) -> Path:
        return self.stage(stage) / "error.json"

    # ── Stage 09: qwen / uncertainty ────────────────────────────────────────

    @property
    def qwen_dir(self) -> Path:
        return self.stage(StageDir.QWEN)

    @property
    def qwen_final_answer_json(self) -> Path:
        return self.qwen_dir / "final_answer.json"

    @property
    def qwen_io_json(self) -> Path:
        return self.qwen_dir / "qwen_io.json"

    @property
    def probabilistic_graph_json(self) -> Path:
        return self.qwen_dir / "probabilistic_graph.json"

    @property
    def uncertainty_metrics_json(self) -> Path:
        return self.qwen_dir / "uncertainty_metrics.json"

    @property
    def uncertainty_distribution_png(self) -> Path:
        return self.qwen_dir / "uncertainty_distribution.png"

    @property
    def calibration_curve_png(self) -> Path:
        return self.qwen_dir / "calibration_curve.png"

    # ── Writers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _serialize(data: JsonLike) -> Any:
        if is_dataclass(data) and not isinstance(data, type):
            return asdict(data)
        if hasattr(data, "to_dict"):
            return data.to_dict()
        return data

    def write_json(self, data: JsonLike, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._serialize(data)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.debug("Wrote JSON → %s", path.relative_to(self.run_dir))
        return path

    def read_json(self, path: Path) -> dict:
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def write_text(self, text: str, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def save_figure(self, fig, path: Path, **kwargs) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, **kwargs)
        logger.debug("Wrote figure → %s", path.relative_to(self.run_dir))
        return path

    def write_run_summary(self, summary: JsonLike) -> Path:
        return self.write_json(summary, self.run_summary_json)

    def patch_run_summary(self, patch: dict) -> Path:
        existing: dict = {}
        if self.run_summary_json.exists():
            existing = self.read_json(self.run_summary_json)
        merged = _deep_merge(existing, patch)
        return self.write_run_summary(merged)

    def write_final_answer(self, answer: dict) -> Path:
        """Write canonical final answer to 09_qwen/final_answer.json only."""
        return self.write_json(answer, self.qwen_final_answer_json)

    def write_phase_error(
        self,
        stage: StageDir | str,
        exc: BaseException,
        *,
        phase_name: str | None = None,
        extra: dict | None = None,
    ) -> Path:
        """Record a phase failure without aborting the full pipeline."""
        name = phase_name or (stage.value if isinstance(stage, StageDir) else str(stage))
        payload: dict[str, Any] = {
            "phase_name": name,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
        }
        if extra:
            payload.update(extra)
        return self.write_json(payload, self.phase_error_json(stage))

    def write_qwen_io(self, final_answer: dict) -> Path:
        """Merge prompt, response, trace, and statistics into qwen_io.json."""
        response = final_answer.get("qwen_response", "") or final_answer.get("explanation", "")
        payload = {
            "prompt": final_answer.get("prompt", ""),
            "response": response,
            "llm_used": final_answer.get("llm_used", False),
            "llm_error": final_answer.get("llm_error"),
            "failure_reason": final_answer.get("failure_reason"),
            "fallback_used": final_answer.get("fallback_used", False),
            "graph_answer": final_answer.get("graph_answer"),
            "llm_answer": final_answer.get("llm_answer"),
            "agreement_score": final_answer.get("agreement_score"),
            "graph_grounded": final_answer.get("graph_grounded", True),
            "confidence": final_answer.get("confidence"),
            "statistics": {
                "response_chars": len(response or ""),
                "prompt_chars": len(final_answer.get("prompt", "") or ""),
            },
        }
        return self.write_json(payload, self.qwen_io_json)
