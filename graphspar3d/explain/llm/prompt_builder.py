"""Structured prompt builder for Qwen2.5-VL."""

from __future__ import annotations

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You verbalize answers for a 3D scene-graph VQA system. You are given a typed result
already computed by a symbolic executor over the scene graph. Use ONLY this evidence.
Never invent objects, counts, colors, or relations. If the result set is empty, answer
"none" or "no" as appropriate. Do not echo the anchor as the answer to a relational question —
the anchor is the reference, not the target.

Camera convention: +x = image-right; smaller depth = closer/front. Relation meanings:
behind = farther; in front of = closer; left/right of = smaller/larger x.
Occlusion: "occludes" / "occluded_by" means the nearer object hides part of the farther one;
the executor result lists objects occluded BY the anchor (targets), not the anchor itself.

By question type:
- counting -> return the integer from the executor (including occlusion counts).
- existence / occlusion_presence -> yes/no matching the executor boolean.
- attribute -> the requested attribute value only.
- relational / spatial -> the related object label(s); if several, list with "; ".
- occlusion_query -> the occluded object label(s) behind the anchor.
- sort/list -> the ordered labels exactly as given.
- counterfactual -> describe the diff (added/removed/changed relations, newly visible objects).

Output strict JSON: {"answer": <int|yes/no|label(s)|none|ordered list>, "explanation": "<one sentence from evidence>"}."""


def _format_evidence_list(evidence: dict, scene_graph: Optional[dict] = None) -> str:
    lines = []
    idx = {}
    if scene_graph:
        from graphspar3d.core.scene_graph_io import build_node_index
        idx = build_node_index(scene_graph)

    for i, label in enumerate(evidence.get("nodes", [])):
        nid = evidence.get("node_ids", [None] * len(evidence.get("nodes", [])))[i] if i < len(evidence.get("node_ids", [])) else None
        node = idx.get(nid, {}) if nid else {}
        parts = [f"label={label}"]
        for key in ("color", "shape", "size", "material"):
            if node.get(key):
                parts.append(f"{key}={node[key]}")
        rel = evidence.get("relation") or ""
        anchor = evidence.get("anchor_label") or ""
        if rel and anchor:
            parts.append(f"relation={rel} relative_to={anchor}")
        lines.append("- " + ", ".join(parts))

    for triple in evidence.get("edge_triples", []):
        if len(triple) >= 3:
            lines.append(f"- Relation: {triple[2]} between {triple[0]} and {triple[1]}")
    return "\n".join(lines) if lines else "- (none)"


def _infer_question_type(question: str) -> str:
    q = question.lower().strip()
    if q.startswith("how many"):
        return "counting"
    if "occlud" in q or "partially hidden" in q or "hidden by" in q:
        return "occlusion"
    if q.startswith("are there") or q.startswith("is there"):
        return "existence"
    if q.startswith("if "):
        return "counterfactual"
    if any(w in q for w in ("behind", "left of", "right of", "in front of", "closest")):
        return "relational"
    if q.startswith("what color") or q.startswith("what shape") or q.startswith("what size"):
        return "attribute"
    if q.startswith("sort") or "front to back" in q or "left to right" in q:
        return "sort/list"
    return "attribute"


def build_prompt(
    question: str,
    evidence: dict,
    trace_dict: dict,
    confidence: Optional[float] = None,
    graph_answer: Optional[str] = None,
    scene_graph: Optional[dict] = None,
    executor_result: Optional[str] = None,
) -> str:
    """Build structured prompt from graph-grounded artifacts."""
    evidence_block = _format_evidence_list(evidence, scene_graph)
    anchor = evidence.get("anchor_label") or "NONE"
    relation = evidence.get("relation") or "NONE"
    typed_answer = graph_answer if graph_answer is not None else "N/A"
    exec_result = executor_result if executor_result is not None else typed_answer
    qtype = _infer_question_type(question)

    edge_lines = []
    for triple in evidence.get("edge_triples", []):
        if len(triple) >= 3:
            edge_lines.append(f"{triple[0]} -> {triple[2]} -> {triple[1]}")

    logger.info(
        "Prompt evidence: %d label(s), anchor=%r, relation=%r, qtype=%s",
        len(evidence.get("nodes", [])),
        anchor if anchor != "NONE" else None,
        relation if relation != "NONE" else None,
        qtype,
    )

    user_block = (
        f"Question: {question}\n"
        f"Question type: {qtype}\n"
        f"Anchor (reference object, if any): {anchor}\n"
        f"Relation requested (if any): {relation}\n"
        f"Executor result (the answer set/value — verbalize THIS): {exec_result}\n"
        f"Full evidence nodes used (id,label,color,shape,size,material):\n{evidence_block}\n"
        f"Relations traversed (source -> rel -> target):\n"
        + ("\n".join(edge_lines) if edge_lines else "- (none)")
        + f"\nExecutor's typed answer (cross-check; trust it over your own guess): {typed_answer}\n"
    )

    return f"SYSTEM:\n{SYSTEM_PROMPT}\n\nUSER:\n{user_block}"
