"""Load Qwen adapter from project configuration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

from graphspar3d.explain.llm.qwen_adapter import QwenAdapter
from graphspar3d.utils.checkpoint_paths import PROJECT_ROOT, resolve_qwen_dir

logger = logging.getLogger(__name__)


def load_qwen_adapter(
    config: Optional[dict] = None,
    models_cfg: Optional[dict] = None,
    force: bool = False,
) -> Optional[QwenAdapter]:
    """
    Instantiate and optionally load Qwen from phase2_5 + models config.

    Returns None when load_model is false and force is false.
    """
    config = config or {}
    models_cfg = models_cfg or {}
    llm_cfg = {**models_cfg.get("qwen", {}), **config.get("llm", {})}

    load_model = force or bool(llm_cfg.get("load_model", False))
    if not load_model:
        return None

    local = resolve_qwen_dir(models_cfg)
    local_str = str(local) if local.exists() and (local / "config.json").exists() else None
    device = llm_cfg.get("device", "cuda")
    model_id = llm_cfg.get("model_id", "Qwen/Qwen2.5-VL-3B-Instruct")

    adapter = QwenAdapter(
        model_id=model_id,
        local_path=local_str,
        device=device,
        load_on_init=True,
    )
    if not adapter.available:
        logger.warning("Qwen load failed: %s", adapter.last_error)
    return adapter


def load_models_yaml() -> dict:
    path = PROJECT_ROOT / "configs" / "models.yaml"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}
