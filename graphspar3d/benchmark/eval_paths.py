"""Config-driven paths for CLEVR evaluation (no hardcoded dataset locations)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

from graphspar3d.benchmark.dataset_paths import PROJECT_ROOT, load_clevr_config, resolve_paths


def resolve_config_path(cfg: dict, key: str, default: str) -> Path:
    raw = cfg.get("eval", {}).get(key, default)
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def resolve_spatial_questions_path(cfg: Optional[dict] = None, *, must_exist: bool = True) -> Path:
    cfg = cfg or load_clevr_config()
    rel = cfg.get("eval", {}).get("spatial_questions", "questions/spatialquestions.json")
    rel_path = Path(rel)
    candidates = []
    if rel_path.is_absolute():
        candidates.append(rel_path)
    else:
        candidates.append(PROJECT_ROOT / rel_path)
        candidates.append(rel_path)
    root = Path(cfg.get("dataset", {}).get("clevr_root", "data/CLEVR_v1.0"))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    candidates.append(root / rel_path)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    target = (PROJECT_ROOT / rel_path).resolve() if not rel_path.is_absolute() else rel_path.resolve()
    if must_exist:
        raise FileNotFoundError(f"Spatial questions file not found: {target}")
    return target


def resolve_eval_questions_path(
    cfg: Optional[dict] = None,
    *,
    eval_dir: Optional[Path] = None,
    questions_override: Optional[Path] = None,
) -> Path:
    """
    Resolve spatialquestions.json for an eval run.

    Prefers explicit override, then run_manifest.json beside eval artifacts,
    then sibling ``../spatialquestions.json`` (e.g. cogent_spatialocc_10k/),
    then config ``eval.spatial_questions``.
    """
    if questions_override is not None:
        path = Path(questions_override)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.is_file():
            return path.resolve()
        raise FileNotFoundError(f"Questions file not found: {path}")

    if eval_dir is not None:
        eval_dir = eval_dir.resolve()
        manifest_path = eval_dir / "run_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw = manifest.get("questions_file")
            if not raw:
                raw = (manifest.get("flags") or {}).get("questions")
            if raw:
                path = Path(raw)
                if path.is_file():
                    return path.resolve()
        sibling = eval_dir.parent / "spatialquestions.json"
        if sibling.is_file():
            return sibling.resolve()

    return resolve_spatial_questions_path(cfg)


def resolve_eval_output_dir(
    cfg: dict,
    dataset: str,
    split: str,
    run_tag: Optional[str],
) -> Path:
    base = resolve_config_path(cfg, "output_base", "outputs/clevr_val")
    tag = run_tag or "baseline"
    layout = cfg.get("eval", {}).get("output_layout", "flat")
    if layout == "flat":
        return (base / tag).resolve()
    return (base / f"{dataset}_{split}" / tag).resolve()


def resolve_eval_images_dir(cfg: dict, dataset: str, split: str) -> Optional[Path]:
    """Optional config override for images directory."""
    raw = cfg.get("eval", {}).get("images_dir")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve() if path.is_dir() else None


def resolve_pipeline_tmp_base(cfg: Optional[dict] = None) -> Path:
    cfg = cfg or load_clevr_config()
    return resolve_config_path(cfg, "pipeline_tmp_base", "outputs/_clevr_pipeline_tmp")


def resolve_config_dir(cfg: Optional[dict] = None) -> Path:
    cfg = cfg or load_clevr_config()
    return resolve_config_path(cfg, "config_dir", "configs")


def resolve_gate_image_filename(cfg: Optional[dict] = None) -> str:
    cfg = cfg or load_clevr_config()
    gate = cfg.get("eval", {}).get("gate", {})
    dataset = gate.get("dataset", "clevr")
    split = gate.get("split", "val")
    image_index = int(gate.get("image_index", 330))
    images_dir, _, _ = resolve_paths(dataset, split, cfg)
    return f"CLEVR_{split}_{image_index:06d}.png"


def resolve_gate_scene_index(cfg: Optional[dict] = None) -> int:
    cfg = cfg or load_clevr_config()
    return int(cfg.get("eval", {}).get("gate", {}).get("image_index", 330))
