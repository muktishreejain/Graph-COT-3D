"""Normalize and compare CLEVR predictions vs ground truth."""

from __future__ import annotations

import re
from typing import Optional


_SYNONYMS = {
    "big": "large",
    "large": "large",
    "small": "small",
    "tiny": "small",
    "matte": "rubber",
    "rubber": "rubber",
    "metal": "metal",
    "metallic": "metal",
    "shiny": "metal",
    "gray": "gray",
    "grey": "gray",
}


def normalize_answer(text: str) -> str:
    if text is None:
        return ""
    s = str(text).strip().lower()
    s = s.replace(";", " ")
    s = re.sub(r"[?.!,;]+$", "", s)
    s = re.sub(r"\s+", " ", s)
    parts = s.split()
    normalized = [_SYNONYMS.get(p, p) for p in parts]
    return " ".join(normalized)


def _try_int(s: str) -> Optional[int]:
    try:
        return int(s.strip())
    except (TypeError, ValueError):
        return None


def answers_match(prediction: str, ground_truth: str) -> bool:
    p = normalize_answer(prediction)
    g = normalize_answer(ground_truth)
    if not g:
        return False
    if p == g:
        return True

    pi, gi = _try_int(p), _try_int(g)
    if pi is not None and gi is not None:
        return pi == gi

    if p in ("yes", "no") or g in ("yes", "no"):
        return p == g

    pred_tokens = set(p.replace(",", " ").split())
    gt_tokens = set(g.replace(",", " ").split())
    if pred_tokens and pred_tokens == gt_tokens:
        return True

    if g in p or p in g:
        if len(g.split()) <= 3 and len(p.split()) <= 5:
            return g in p
    return False
