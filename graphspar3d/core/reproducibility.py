"""Reproducibility helpers for Phases 2–5 experiments."""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_phase_config(config_path: Optional[Path] = None) -> dict:
    root = PROJECT_ROOT
    path = config_path or root / "configs" / "phase2_5.yaml"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def save_experiment_meta(output_dir: Path, meta: Dict[str, Any]) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%S"))
    path = output_dir / "experiment_meta.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return path


def write_json(data: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path
