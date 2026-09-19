"""Typed configuration fragments loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PerceptionConfig:
    use_geometry_shape: bool = True
    use_size_estimator: bool = True
    use_sam_score_in_uncertainty: bool = True

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "PerceptionConfig":
        data = data or {}
        return cls(
            use_geometry_shape=bool(data.get("use_geometry_shape", True)),
            use_size_estimator=bool(data.get("use_size_estimator", True)),
            use_sam_score_in_uncertainty=bool(data.get("use_sam_score_in_uncertainty", True)),
        )

    def any_enabled(self) -> bool:
        return self.use_geometry_shape or self.use_size_estimator


@dataclass
class VizConfig:
    mode: str = "minimal"
    save_3d_views: List[str] = field(default_factory=lambda: ["isometric"])
    min_calib_samples: int = 30

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "VizConfig":
        data = data or {}
        views = data.get("save_3d_views", ["isometric"])
        return cls(
            mode=str(data.get("mode", "minimal")),
            save_3d_views=list(views),
            min_calib_samples=int(data.get("min_calib_samples", 30)),
        )

    def is_minimal(self) -> bool:
        return self.mode.lower() != "full"


def load_merged_config(config_dir: Optional[Path] = None) -> dict:
    """Load default.yaml then merge other configs (later files override)."""
    config_dir = config_dir or (PROJECT_ROOT / "configs")
    merged: dict = {}
    for name in ("default.yaml", "models.yaml", "clevr.yaml", "pipeline.yaml", "attributes.yaml", "phase2_5.yaml"):
        path = config_dir / name
        if path.exists():
            with open(path, encoding="utf-8") as f:
                merged.update(yaml.safe_load(f) or {})
    return merged


def load_viz_config(config: Optional[dict] = None, config_dir: Optional[Path] = None) -> VizConfig:
    cfg = config if config is not None else load_merged_config(config_dir)
    return VizConfig.from_dict(cfg.get("viz", {}))


def load_perception_config(config: Optional[dict] = None, config_dir: Optional[Path] = None) -> PerceptionConfig:
    cfg = config if config is not None else load_merged_config(config_dir)
    return PerceptionConfig.from_dict(cfg.get("perception", {}))


def create_eval_dir(output_base: Path, timestamp: Optional[str] = None) -> Path:
    """Create outputs/eval_<timestamp>/ for batch calibration artifacts."""
    import time
    ts = timestamp or time.strftime("%Y%m%d_%H%M%S")
    path = Path(output_base) / f"eval_{ts}"
    path.mkdir(parents=True, exist_ok=True)
    return path
