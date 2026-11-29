"""CLEVR question type classification."""

from __future__ import annotations

import re
from typing import Optional


def classify_question_type(question: str, program: Optional[list] = None) -> str:
    """
    Classify into: attribute, counting, relation, multi-hop, existence, comparison.
    """
    program = program or []
    funcs = [step.get("function", "") for step in program if isinstance(step, dict)]
    q = question.lower().strip()

    if funcs:
        if any(f.startswith("same_") or f in ("equal", "equal_color", "equal_shape") for f in funcs):
            return "comparison"
        if "greater_than" in funcs or "less_than" in funcs:
            return "comparison"
        if "count" in funcs:
            return "counting"
        if "exist" in funcs:
            return "existence"
        relate_count = sum(1 for f in funcs if "relate" in f or f.endswith("_of"))
        if relate_count >= 2:
            return "multi-hop"
        if any("relate" in f for f in funcs):
            return "relation"
        if any(f.startswith("query_") or f.startswith("filter_") for f in funcs):
            return "attribute"

    if re.match(r"^how many\b", q):
        return "counting"
    if re.match(r"^(are there|is there)\b", q):
        return "existence"
    if "same" in q and ("as" in q or "color" in q or "shape" in q or "material" in q or "size" in q):
        return "comparison"
    if " or " in q and "more" in q:
        return "comparison"
    relation_words = ("behind", "front", "left of", "right of", "above", "below", "next to", "near")
    hits = sum(1 for w in relation_words if w in q)
    if hits >= 2:
        return "multi-hop"
    if hits == 1:
        return "relation"
    if re.match(r"^what (color|shape|material|size)\b", q):
        return "attribute"
    if re.match(r"^what is the (color|shape|material|size)\b", q):
        return "attribute"
    return "attribute"
