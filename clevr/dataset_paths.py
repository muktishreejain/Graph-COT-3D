"""Resolve CLEVR / CLEVR-CoGenT image, question, and scene paths from config."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_clevr_config(config_path: Optional[Path] = None) -> dict:
    import yaml

    path = config_path or (PROJECT_ROOT / "configs" / "clevr.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _root_path(cfg: dict, dataset: str) -> Path:
    ds = cfg.get("dataset", {})
    key = "clevr_root" if dataset == "clevr" else "cogent_root"
    raw = ds.get(key) or ds.get("data_root", "data/CLEVR_v1.0")
    root = Path(raw)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    if root.is_dir():
        return root.resolve()
    # Common alternate: cogent extracted as CLEVR_CoGenT_v1.0
    if dataset == "cogent":
        alt = PROJECT_ROOT / "data" / "CLEVR_CoGenT_v1.0"
        if alt.is_dir():
            return alt.resolve()
    raise FileNotFoundError(f"Dataset root not found for {dataset!r}: {root}")


def _first_existing(*candidates: Path) -> Optional[Path]:
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def _resolve_questions_file(root: Path, dataset: str, split: str) -> Path:
    qdir = root / "questions"
    if dataset == "clevr":
        path = qdir / f"CLEVR_{split}_questions.json"
    else:
        path = _first_existing(
            qdir / f"CLEVR_CoGenT_{split}_questions.json",
            qdir / f"CLEVR_{split}_questions.json",
        )
        if path is None:
            path = qdir / f"CLEVR_CoGenT_{split}_questions.json"
    if not path.is_file():
        raise FileNotFoundError(f"Questions file not found: {path}")
    return path.resolve()


def _resolve_scenes_file(root: Path, dataset: str, split: str) -> Optional[Path]:
    sdir = root / "scenes"
    if dataset == "clevr":
        path = sdir / f"CLEVR_{split}_scenes.json"
    else:
        found = _first_existing(
            sdir / f"CLEVR_CoGenT_{split}_scenes.json",
            sdir / f"CLEVR_{split}_scenes.json",
        )
        path = found if found else sdir / f"CLEVR_CoGenT_{split}_scenes.json"
    return path.resolve() if path.is_file() else None


def resolve_paths(
    dataset: str,
    split: str,
    cfg: Optional[Union[dict, Path]] = None,
    *,
    require_images: bool = True,
) -> Tuple[Path, Path, Optional[Path]]:
    """
    Return (images_dir, questions_file, scenes_file|None).

    Raises FileNotFoundError naming the first missing required path.
    """
    dataset = dataset.lower().strip()
    if dataset not in ("clevr", "cogent"):
        raise ValueError(f"dataset must be 'clevr' or 'cogent', got {dataset!r}")

    if isinstance(cfg, Path):
        cfg = load_clevr_config(cfg)
    elif cfg is None:
        cfg = load_clevr_config()

    root = _root_path(cfg, dataset)
    images_dir = root / "images" / split
    if require_images and not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    questions_file = _resolve_questions_file(root, dataset, split)
    scenes_file = _resolve_scenes_file(root, dataset, split)
    return images_dir.resolve(), questions_file, scenes_file


def resolve_image_path(
    image_filename: str,
    dataset: str,
    split: str,
    cfg: Optional[Union[dict, Path]] = None,
) -> Path:
    images_dir, _, _ = resolve_paths(dataset, split, cfg)
    path = images_dir / image_filename
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    return path.resolve()
