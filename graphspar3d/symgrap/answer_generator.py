"""Graph-grounded answer formatting (no LLM)."""

from __future__ import annotations

from typing import Any


def format_answer(raw_result: Any, question: str) -> str:
    """Convert executor result to CLEVR-style answer string."""
    q = question.lower().strip()

    if isinstance(raw_result, bool):
        return "yes" if raw_result else "no"

    if isinstance(raw_result, int):
        return str(raw_result)

    if isinstance(raw_result, str):
        if raw_result in ("none", "unknown", ""):
            if q.startswith("how many"):
                return "0"
            if "are there" in q or "is there" in q:
                return "no"
            return "none"
        return raw_result

    return str(raw_result)


def build_answer_payload(
    question: str,
    raw_result: Any,
    trace_dict: dict,
    *,
    ambiguous_referent: bool = False,
    program_incomplete: bool = False,
    compile_report: Any = None,
) -> dict:
    if program_incomplete or raw_result == "cannot compile":
        answer_str = "cannot compile" if raw_result == "cannot compile" else format_answer(raw_result, question)
        confidence = 0.15
    else:
        answer_str = format_answer(raw_result, question)
        if trace_dict.get("compiled_program", "").startswith("QueryAttribute(label)"):
            confidence = 0.35
        else:
            confidence = 0.35 if ambiguous_referent else 0.85
        if program_incomplete:
            confidence = min(confidence, 0.2)
        if ambiguous_referent:
            confidence = min(confidence, 0.5)

    path_conf = trace_dict.get("answer_confidence")
    if path_conf is not None:
        confidence = min(confidence, float(path_conf))

    payload = {
        "question": question,
        "answer": answer_str,
        "raw_result": raw_result,
        "reasoning_steps": trace_dict.get("num_steps", 0),
        "graph_grounded": True,
        "llm_used": False,
        "confidence": confidence,
        "ambiguous_referent": ambiguous_referent,
        "program_incomplete": program_incomplete,
        "compiled_program": trace_dict.get("compiled_program"),
        "lemmatized_tokens": trace_dict.get("lemmatized_tokens", []),
        "unconsumed_tokens": trace_dict.get("unconsumed_tokens", []),
    }
    if trace_dict.get("confidence_notes"):
        payload["confidence_notes"] = trace_dict["confidence_notes"]
    if path_conf is not None:
        payload["answer_confidence"] = path_conf
    if compile_report is not None:
        payload["compile_warnings"] = list(getattr(compile_report, "warnings", []))
    if ambiguous_referent:
        payload["ambiguous_candidates"] = trace_dict.get("ambiguous_candidates", [])
    return payload
