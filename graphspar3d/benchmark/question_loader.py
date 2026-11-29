"""Load and group CLEVR questions by image."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def resolve_questions_file(questions_dir: Path, images_dir: Path, questions_file: Optional[Path]) -> Path:
    """Resolve CLEVR template questions JSON (fallback / legacy path)."""
    if questions_file is not None:
        path = Path(questions_file).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Questions file not found: {path}")
        return path

    questions_dir = Path(questions_dir).resolve()
    if not questions_dir.is_dir():
        raise FileNotFoundError(f"Questions directory not found: {questions_dir}")

    split_name = images_dir.name
    split_hint = split_name.lower()
    candidates = [
        questions_dir / "spatialquestions.json",
        questions_dir / f"CLEVR_CoGenT_{split_name}_questions.json",
        questions_dir / f"CLEVR_CoGenT_{split_hint}_questions.json",
        questions_dir / f"CLEVR_{split_name}_questions.json",
        questions_dir / f"CLEVR_{split_hint}_questions.json",
        questions_dir / "CLEVR_val_questions.json",
        questions_dir / "CLEVR_test_questions.json",
    ]
    for c in candidates:
        if c.exists():
            logger.info("Auto-selected questions file: %s", c)
            return c.resolve()
    raise FileNotFoundError(f"No CLEVR questions JSON found in {questions_dir}")


def validate_paths(
    questions_file: Path,
    images_dir: Path,
    output_dir: Path,
) -> None:
    questions_file = Path(questions_file).resolve()
    images_dir = Path(images_dir).resolve()
    if not questions_file.is_file():
        raise FileNotFoundError(f"Questions file missing: {questions_file}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory missing: {images_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)


def load_questions_by_image(questions_file: Path) -> Tuple[Dict[str, List[dict]], bool]:
    """
    Return mapping image_filename → list of question records.
    Second value: whether ground-truth answers are present.
    """
    with open(questions_file, encoding="utf-8") as f:
        payload = json.load(f)
    questions = payload.get("questions", payload)
    by_image: Dict[str, List[dict]] = defaultdict(list)
    has_answers = False
    for q in questions:
        img = q.get("image_filename")
        if not img:
            continue
        by_image[img].append(q)
        if "answer" in q:
            has_answers = True
    return dict(by_image), has_answers


def image_folder_name(image_filename: str) -> str:
    stem = Path(image_filename).stem
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-1].isdigit():
        return f"image_{int(parts[-1]):06d}"
    return f"image_{stem}"
