"""Graph-guided chain-of-thought from reasoning trace."""

from __future__ import annotations

from typing import Any, Dict, List


def build_graph_cot(trace_dict: dict, answer_dict: dict) -> dict:
    """
    Convert deterministic reasoning trace into explicit CoT steps.

    Each step links graph operations to natural-language rationale.
    """
    steps: List[dict] = []
    for s in trace_dict.get("steps", []):
        op = s.get("operation", s.get("op", "step"))
        desc = s.get("description", "")
        steps.append({
            "step": s.get("step", len(steps) + 1),
            "operation": op,
            "thought": desc,
            "input_nodes": s.get("input_nodes", []),
            "output_nodes": s.get("output_nodes", []),
            "result": s.get("result"),
        })

    summary_lines = [
        f"Step {st['step']}: {st['thought']}" for st in steps
    ]
    if answer_dict.get("answer") is not None:
        summary_lines.append(f"Final answer: {answer_dict['answer']}")

    return {
        "question": trace_dict.get("question", ""),
        "compiled_program": trace_dict.get("compiled_program"),
        "lemmatized_tokens": trace_dict.get("lemmatized_tokens", []),
        "program_incomplete": trace_dict.get("program_incomplete", False),
        "unconsumed_tokens": trace_dict.get("unconsumed_tokens", []),
        "ambiguous_referent": trace_dict.get("ambiguous_referent", False),
        "num_steps": len(steps),
        "steps": steps,
        "final_answer": answer_dict.get("answer"),
        "confidence": answer_dict.get("confidence"),
        "summary": "\n".join(summary_lines),
    }


def save_graph_cot(
    trace_dict: dict,
    answer_dict: dict,
    output_dir,
) -> Dict[str, Any]:
    """Build and return graph CoT payload (caller writes JSON)."""
    return build_graph_cot(trace_dict, answer_dict)
