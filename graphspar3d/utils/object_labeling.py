"""
Canonical CLEVR object naming for pipeline outputs.

Resolves merged / duplicated detection phrases (e.g. ``purple cube purple cylinder``)
into exactly one label: ``<size> <color> <shape>``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

CLEVR_SIZES = frozenset({"large", "small"})
CLEVR_COLORS = frozenset({
    "gray", "red", "blue", "green", "yellow", "brown", "purple", "cyan",
})
CLEVR_SHAPES = frozenset({"cube", "sphere", "cylinder"})
SHAPE_ALIASES = {"ball": "sphere"}

_TOKEN_RE = re.compile(r"[a-z]+")


class LabelValidationError(ValueError):
    """Raised when a label cannot be validated as canonical."""


@dataclass(frozen=True)
class PhraseCandidate:
    """One ``(size?, color?, shape)`` phrase extracted from a raw label."""
    size: Optional[str]
    color: Optional[str]
    shape: str
    end_index: int
    score: float


def _tokenize(raw_label: str) -> List[str]:
    return _TOKEN_RE.findall(str(raw_label).lower())


def _normalize_shape(token: str) -> Optional[str]:
    if token in CLEVR_SHAPES:
        return token
    return SHAPE_ALIASES.get(token)


def extract_phrase_candidates(raw_label: str) -> List[PhraseCandidate]:
    """
    Extract every ``… <shape>`` phrase from a possibly merged label.

    Example: ``purple cube purple cylinder`` → two candidates ending at
    ``cube`` and ``cylinder``.
    """
    tokens = _tokenize(raw_label)
    candidates: List[PhraseCandidate] = []

    for idx, token in enumerate(tokens):
        shape = _normalize_shape(token)
        if shape is None:
            continue

        size: Optional[str] = None
        color: Optional[str] = None
        for back in range(idx - 1, max(idx - 3, -1), -1):
            prev = tokens[back]
            if prev in CLEVR_SIZES and size is None:
                size = prev
            elif prev in CLEVR_COLORS and color is None:
                color = prev

        score = 1.0
        if color is not None:
            score += 2.0
        if size is not None:
            score += 1.0
        # Prefer later, more complete phrases when scores tie.
        score += 0.05 * idx

        candidates.append(
            PhraseCandidate(size=size, color=color, shape=shape, end_index=idx, score=score)
        )

    return candidates


def infer_size_from_bbox(
    bbox: Optional[Sequence[float]],
    scene_bbox_areas: Optional[Sequence[float]],
    *,
    small_ratio: float = 0.65,
) -> str:
    """Infer ``large`` / ``small`` from 2D bbox area relative to the scene."""
    if bbox is None or len(bbox) < 4:
        return "large"

    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 0.0:
        return "large"

    if not scene_bbox_areas:
        return "large"

    areas = [float(a) for a in scene_bbox_areas if float(a) > 0.0]
    if not areas:
        return "large"

    import statistics

    median_area = statistics.median(areas)
    if median_area <= 0.0:
        return "large"
    return "small" if area < small_ratio * median_area else "large"


def infer_shape_from_extent(extent: Optional[Sequence[float]]) -> str:
    """Estimate shape from 3D extent ratios (VGGT world units)."""
    if extent is None or len(extent) < 3:
        return "unknown"

    dims = sorted(abs(float(v)) for v in extent[:3])
    if dims[0] <= 1e-6:
        return "unknown"

    compactness = dims[0] / dims[2]
    elongation = dims[2] / max(dims[1], 1e-6)

    if elongation >= 1.35 or (dims[2] / dims[0]) >= 1.75:
        return "cylinder"
    if compactness >= 0.82:
        return "sphere"
    return "cube"


def _shape_match_score(shape: str, extent: Optional[Sequence[float]]) -> float:
    inferred = infer_shape_from_extent(extent)
    if inferred == "unknown":
        return 0.0
    return 2.0 if shape == inferred else 0.0


def _select_phrase(
    candidates: List[PhraseCandidate],
    *,
    extent: Optional[Sequence[float]] = None,
    bbox: Optional[Sequence[float]] = None,
    scene_bbox_areas: Optional[Sequence[float]] = None,
) -> Optional[PhraseCandidate]:
    if not candidates:
        return None

    if len(candidates) == 1:
        return candidates[0]

    unique_shapes = {c.shape for c in candidates}
    if len(unique_shapes) > 1 and extent is not None:
        best = max(
            candidates,
            key=lambda c: (_shape_match_score(c.shape, extent), c.score),
        )
        if _shape_match_score(best.shape, extent) > 0.0:
            return best

    # Conflicting sizes on the same shape → trust bbox scale, keep best phrase.
    return max(candidates, key=lambda c: c.score)


def _select_size(
    candidates: List[PhraseCandidate],
    *,
    bbox: Optional[Sequence[float]] = None,
    scene_bbox_areas: Optional[Sequence[float]] = None,
) -> str:
    sizes = [c.size for c in candidates if c.size in CLEVR_SIZES]
    if len(sizes) == 1:
        return sizes[0]
    return infer_size_from_bbox(bbox, scene_bbox_areas)


def _select_color(
    candidates: List[PhraseCandidate],
    *,
    classified_color: Optional[str] = None,
) -> str:
    if classified_color and classified_color in CLEVR_COLORS:
        return classified_color

    colors = [c.color for c in candidates if c.color in CLEVR_COLORS]
    if len(colors) == 1:
        return colors[0]
    if colors:
        # Highest-confidence phrase color (last complete phrase wins on ties).
        best = max(candidates, key=lambda c: c.score)
        if best.color in CLEVR_COLORS:
            return best.color
        from collections import Counter
        return Counter(colors).most_common(1)[0][0]
    return "unknown"


def _select_shape(
    candidates: List[PhraseCandidate],
    *,
    classified_shape: Optional[str] = None,
    extent: Optional[Sequence[float]] = None,
) -> str:
    phrase = _select_phrase(
        candidates,
        extent=extent,
    )
    if phrase is not None:
        if len({c.shape for c in candidates}) == 1:
            return phrase.shape
        if extent is not None and _shape_match_score(phrase.shape, extent) > 0.0:
            return phrase.shape

    shapes = [c.shape for c in candidates]
    if len(shapes) == 1:
        return shapes[0]

    if classified_shape in CLEVR_SHAPES and classified_shape in shapes:
        return classified_shape

    inferred = infer_shape_from_extent(extent)
    if inferred in shapes:
        return inferred

    if phrase is not None:
        return phrase.shape
    if classified_shape in CLEVR_SHAPES:
        return classified_shape
    if inferred in CLEVR_SHAPES:
        return inferred
    return "cube"


def canonicalize_object_label(
    raw_label: str,
    *,
    color: Optional[str] = None,
    shape: Optional[str] = None,
    extent: Optional[Sequence[float]] = None,
    bbox: Optional[Sequence[float]] = None,
    scene_bbox_areas: Optional[Sequence[float]] = None,
) -> str:
    """
    Build one canonical CLEVR label: ``<size> <color> <shape>``.

    Args:
        raw_label:          Noisy detection / mask label (may contain merges).
        color:              Optional crop-classified color (Stage 5).
        shape:              Optional label-derived shape hint (Stage 5).
        extent:             Optional 3D extent for shape disambiguation.
        bbox:               Optional 2D bbox for size inference.
        scene_bbox_areas:   All object bbox areas in the scene for relative size.
    """
    candidates = extract_phrase_candidates(raw_label)

    tokens = _tokenize(raw_label)
    lone_color = next((t for t in tokens if t in CLEVR_COLORS), None)
    lone_shape = next((t for t in tokens if _normalize_shape(t)), None)
    lone_size = next((t for t in tokens if t in CLEVR_SIZES), None)
    if lone_shape is not None:
        lone_shape = _normalize_shape(lone_shape)

    if not candidates and lone_shape is not None:
        candidates = [
            PhraseCandidate(
                size=lone_size,
                color=lone_color,
                shape=lone_shape,
                end_index=0,
                score=1.0 + (2.0 if lone_color else 0.0) + (1.0 if lone_size else 0.0),
            )
        ]

    size = _select_size(candidates, bbox=bbox, scene_bbox_areas=scene_bbox_areas)
    final_color = _select_color(candidates, classified_color=color)
    if final_color == "unknown" and lone_color in CLEVR_COLORS:
        final_color = lone_color

    final_shape = _select_shape(
        candidates,
        classified_shape=shape,
        extent=extent,
    )
    if final_shape == "cube" and not candidates and lone_shape is None:
        inferred = infer_shape_from_extent(extent)
        if inferred in CLEVR_SHAPES:
            final_shape = inferred

    canonical = f"{size} {final_color} {final_shape}"
    validate_canonical_label(canonical)
    return canonical


def validate_canonical_label(label: str) -> None:
    """
    Verify exactly one size, one color, and one shape.

    Raises:
        LabelValidationError: if the label is not canonical.
    """
    tokens = label.lower().split()
    if len(tokens) != 3:
        raise LabelValidationError(
            f"Label must have exactly 3 tokens '<size> <color> <shape>', got {label!r}"
        )

    size, color, shape = tokens
    errors: List[str] = []

    if size not in CLEVR_SIZES:
        errors.append(f"invalid size {size!r}")
    if color not in CLEVR_COLORS and color != "unknown":
        errors.append(f"invalid color {color!r}")
    if shape not in CLEVR_SHAPES:
        errors.append(f"invalid shape {shape!r}")

    if errors:
        raise LabelValidationError(f"Non-canonical label {label!r}: {', '.join(errors)}")


def bbox_area(bbox: Optional[Sequence[float]]) -> float:
    if bbox is None or len(bbox) < 4:
        return 0.0
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def normalize_object_labels(
    objects: Sequence[dict],
    *,
    use_classified_color: bool = False,
    use_classified_shape: bool = False,
) -> List[str]:
    """
    Canonicalize labels for a batch of object dicts before writing outputs.

    Returns:
        List of canonical labels in the same order as ``objects``.
    """
    scene_areas = [bbox_area(obj.get("bbox")) for obj in objects]
    canonical_labels: List[str] = []

    for obj in objects:
        raw = str(obj.get("label", "object"))
        classified_color = obj.get("color") if use_classified_color else None
        classified_shape = obj.get("shape") if use_classified_shape else None

        canonical = canonicalize_object_label(
            raw,
            color=classified_color,
            shape=classified_shape,
            extent=obj.get("extent"),
            bbox=obj.get("bbox"),
            scene_bbox_areas=scene_areas,
        )
        validate_canonical_label(canonical)
        canonical_labels.append(canonical)
        if canonical != raw:
            logger.info("  Label normalized: %r → %r", raw, canonical)

    return canonical_labels
