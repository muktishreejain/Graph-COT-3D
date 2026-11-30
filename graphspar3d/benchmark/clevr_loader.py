"""
CLEVR Dataset Loaders
======================
Unified loaders for CLEVR, CLEVR-Humans, and CLEVR-CoGenT.

Expected directory layout (CLEVR v1.0):
    data/CLEVR_v1.0/
        images/{split}/CLEVR_{split}_{idx:06d}.png
        questions/CLEVR_{split}_questions.json
        scenes/CLEVR_{split}_scenes.json          (optional)

Each loader yields sample dicts:
    {
        "image":         PIL.Image (RGB),
        "question":      str,
        "answer":        str,
        "image_id":      str,
        "image_path":    Path,
        "question_id":   str,
        "question_family": str | None,
        "scene":         dict | None,   (GT scene JSON if available)
        "split":         str,
        "dataset":       str,
    }
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from PIL import Image

logger = logging.getLogger(__name__)


# ── Base ──────────────────────────────────────────────────────────────────────

class _BaseCLEVRDataset(ABC):
    _DATASET_NAME = "clevr"

    def __init__(
        self,
        root: str | Path,
        split: str = "val",
        max_samples: Optional[int] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.max_samples = max_samples
        self._samples: List[Dict[str, Any]] = []
        self._load()

    @abstractmethod
    def _load(self) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._samples[idx]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self._samples)

    def _load_image(self, path: Path) -> Optional[Image.Image]:
        try:
            return Image.open(path).convert("RGB")
        except Exception as exc:
            logger.warning("Cannot load image %s: %s", path, exc)
            return None

    def _load_json(self, path: Path) -> Optional[Any]:
        try:
            with open(path) as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Cannot load JSON %s: %s", path, exc)
            return None


# ── CLEVR v1.0 ────────────────────────────────────────────────────────────────

class CLEVRDataset(_BaseCLEVRDataset):
    """Standard CLEVR v1.0 dataset."""

    _DATASET_NAME = "clevr"

    def _load(self) -> None:
        questions_path = (
            self.root / "questions" / f"CLEVR_{self.split}_questions.json"
        )
        scenes_path = self.root / "scenes" / f"CLEVR_{self.split}_scenes.json"
        images_dir = self.root / "images" / self.split

        if not questions_path.exists():
            raise FileNotFoundError(
                f"Questions file not found: {questions_path}\n"
                f"Download CLEVR v1.0 from https://cs.stanford.edu/people/jcjohns/clevr/"
            )

        logger.info("Loading CLEVR %s from %s …", self.split, self.root)
        questions_data = self._load_json(questions_path)
        if questions_data is None:
            raise ValueError(f"Failed to parse {questions_path}")
        questions = questions_data["questions"]

        # Optional GT scenes
        scenes_by_id: Dict[str, dict] = {}
        if scenes_path.exists():
            scenes_data = self._load_json(scenes_path)
            if scenes_data:
                for sc in scenes_data.get("scenes", []):
                    scenes_by_id[sc.get("image_filename", "")] = sc

        count = 0
        for q in questions:
            if self.max_samples and count >= self.max_samples:
                break

            img_filename = q["image_filename"]
            img_path = images_dir / img_filename
            image = self._load_image(img_path)
            if image is None:
                continue

            sample: Dict[str, Any] = {
                "image": image,
                "question": q["question"],
                "answer": q.get("answer", ""),
                "image_id": img_filename.replace(".png", ""),
                "image_path": img_path,
                "question_id": str(q.get("question_index", count)),
                "question_family": q.get("question_family_index"),
                "scene": scenes_by_id.get(img_filename),
                "split": self.split,
                "dataset": self._DATASET_NAME,
            }
            self._samples.append(sample)
            count += 1

        logger.info("  Loaded %d samples (%s / %s)", len(self._samples), self.split, self._DATASET_NAME)


# ── CLEVR-Humans ──────────────────────────────────────────────────────────────

class CLEVRHumansDataset(_BaseCLEVRDataset):
    """
    CLEVR-Humans dataset (natural language questions crowdsourced by humans).
    Expected layout mirrors CLEVR v1.0 but questions JSON has a different schema.
    """

    _DATASET_NAME = "clevr_humans"

    def _load(self) -> None:
        questions_path = self.root / "questions" / f"CLEVR-Humans-{self.split}.json"
        if not questions_path.exists():
            # Try alternative naming
            questions_path = self.root / "questions" / f"CLEVR_humans_{self.split}_questions.json"
        if not questions_path.exists():
            raise FileNotFoundError(
                f"CLEVR-Humans questions not found under {self.root / 'questions'}"
            )

        images_dir = self.root / "images" / self.split
        questions_data = self._load_json(questions_path)
        if questions_data is None:
            raise ValueError(f"Failed to parse {questions_path}")
        questions = questions_data.get("questions", questions_data)

        count = 0
        for q in questions:
            if self.max_samples and count >= self.max_samples:
                break

            img_filename = q.get("image_filename") or q.get("image", "")
            img_path = images_dir / img_filename
            image = self._load_image(img_path)
            if image is None:
                continue

            self._samples.append({
                "image": image,
                "question": q.get("question", ""),
                "answer": q.get("answer", ""),
                "image_id": img_filename.replace(".png", ""),
                "image_path": img_path,
                "question_id": str(q.get("question_index", count)),
                "question_family": None,
                "scene": None,
                "split": self.split,
                "dataset": self._DATASET_NAME,
            })
            count += 1

        logger.info("  Loaded %d samples (%s / %s)", len(self._samples), self.split, self._DATASET_NAME)


# ── CLEVR-CoGenT ──────────────────────────────────────────────────────────────

class CLEVRCoGenTDataset(CLEVRDataset):
    """
    CLEVR-CoGenT dataset (compositional generalisation test).
    Condition A: cubes are gray/blue/brown/yellow; cylinders are red/green/purple/cyan.
    Condition B: reversed.

    Layout mirrors CLEVR v1.0 but split names include condition:
        CLEVR_CoGenT_trainA / CLEVR_CoGenT_valA / CLEVR_CoGenT_valB
    """

    _DATASET_NAME = "clevr_cogent"

    def __init__(
        self,
        root: str | Path,
        split: str = "valA",
        max_samples: Optional[int] = None,
    ):
        super().__init__(root=root, split=split, max_samples=max_samples)

    def _load(self) -> None:
        questions_path = (
            self.root / "questions" / f"CLEVR_CoGenT_{self.split}_questions.json"
        )
        images_dir = self.root / "images" / self.split

        if not questions_path.exists():
            raise FileNotFoundError(
                f"CLEVR-CoGenT questions not found: {questions_path}\n"
                f"Valid splits: trainA, valA, valB"
            )

        questions_data = self._load_json(questions_path)
        if questions_data is None:
            raise ValueError(f"Failed to parse {questions_path}")
        questions = questions_data["questions"]

        count = 0
        for q in questions:
            if self.max_samples and count >= self.max_samples:
                break

            img_filename = q["image_filename"]
            img_path = images_dir / img_filename
            image = self._load_image(img_path)
            if image is None:
                continue

            self._samples.append({
                "image": image,
                "question": q["question"],
                "answer": q.get("answer", ""),
                "image_id": img_filename.replace(".png", ""),
                "image_path": img_path,
                "question_id": str(q.get("question_index", count)),
                "question_family": q.get("question_family_index"),
                "scene": None,
                "split": self.split,
                "dataset": self._DATASET_NAME,
            })
            count += 1

        logger.info("  Loaded %d samples (%s / %s)", len(self._samples), self.split, self._DATASET_NAME)
