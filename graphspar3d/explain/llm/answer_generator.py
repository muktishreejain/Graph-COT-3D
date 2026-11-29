"""Final answer generation with optional Qwen2.5-VL."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from graphspar3d.explain.llm.prompt_builder import build_prompt

logger = logging.getLogger(__name__)

DEFAULT_ARBITRATION = {
    "agreement_threshold": 0.5,
    "numeric_consistency_required": True,
}


def load_arbitration_config(config: Optional[dict] = None) -> dict:
    cfg = dict(DEFAULT_ARBITRATION)
    if config:
        qa = config.get("qa", config.get("phase2", {}).get("arbitration", {}))
        cfg.update({k: qa[k] for k in cfg if k in qa})
    return cfg


def generate_final_answer(
    question: str,
    graph_answer: str,
    evidence: dict,
    trace_dict: dict,
    confidence: Optional[float] = None,
    qwen_adapter=None,
    arbitration_config: Optional[dict] = None,
) -> dict:
    """
    Produce final answer payload.

    Uses Qwen when available; otherwise template from graph-grounded answer.
    """
    arb = load_arbitration_config(arbitration_config)
    threshold = float(arb.get("agreement_threshold", 0.5))

    prompt = build_prompt(
        question,
        evidence,
        trace_dict,
        confidence,
        graph_answer=graph_answer,
        scene_graph=arbitration_config.get("scene_graph") if arbitration_config else None,
        executor_result=graph_answer,
    )

    llm_output = ""
    llm_error = None
    failure_reason = None
    fallback_used = False
    llm_answer = None
    agreement_score = None
    final_answer = graph_answer
    final_confidence = confidence if confidence is not None else 0.5
    graph_grounded = True

    evidence_node_count = len(evidence.get("node_ids", evidence.get("nodes", [])))

    if _is_numeric_count_question(question) and arb.get("numeric_consistency_required", True):
        derived = _reconcile_numeric_answer(final_answer, evidence_node_count, trace_dict)
        if derived != final_answer:
            logger.warning(
                "Numeric re-derive: graph_answer=%r evidence_count=%d → %r",
                final_answer, evidence_node_count, derived,
            )
            final_answer = derived
            failure_reason = failure_reason or "numeric_answer_rederived_from_evidence"

    if qwen_adapter is not None and qwen_adapter.available:
        llm_output = qwen_adapter.generate(prompt)
        llm_used = bool(llm_output)
        if llm_used:
            llm_answer = llm_output.strip().split("\n")[0][:200]
            agreement_score = _answer_agreement(final_answer, llm_answer)
            explanation = llm_output
            logger.info("Agreement score: %.4f (graph=%r, llm=%r)", agreement_score, final_answer, llm_answer)
            if agreement_score < threshold:
                final_confidence = min(final_confidence, agreement_score)
                fallback_used = True
                failure_reason = (
                    failure_reason
                    or f"graph/LLM disagreement: graph={final_answer}, llm={llm_answer}"
                )
                if _prefer_symbolic_answer(question):
                    graph_grounded = True
                    logger.warning(
                        "Arbitration: low agreement — keeping symbolic answer %r for %s question",
                        final_answer,
                        _question_arbitration_class(question),
                    )
                else:
                    graph_grounded = False
                    logger.warning("Arbitration: low agreement — %s", failure_reason)
        else:
            failure_reason = getattr(qwen_adapter, "last_error", None) or "qwen_generate_empty"
            fallback_used = True
            explanation = _template_explanation(question, final_answer, evidence)
        llm_error = getattr(qwen_adapter, "last_error", None) if not llm_used else None
    else:
        explanation = _template_explanation(question, final_answer, evidence)
        llm_used = False
        fallback_used = True
        if qwen_adapter is None:
            failure_reason = "qwen_not_loaded"
        else:
            failure_reason = getattr(qwen_adapter, "last_error", None) or "qwen_unavailable"

    consistency_ok, consistency_msg = _check_explanation_consistency(
        final_answer, explanation, evidence_node_count, question,
    )
    if not consistency_ok:
        final_confidence = min(final_confidence, 0.25)
        fallback_used = True
        failure_reason = failure_reason or consistency_msg
        graph_grounded = False
        logger.warning("Explanation consistency failed: %s", consistency_msg)

    logger.info(
        "Arbitration decision: answer=%r confidence=%.3f grounded=%s fallback=%s reason=%s",
        final_answer, final_confidence, graph_grounded, fallback_used, failure_reason,
    )

    return {
        "answer": final_answer,
        "graph_answer": graph_answer,
        "confidence": round(final_confidence, 4),
        "explanation": explanation,
        "graph_grounded": graph_grounded,
        "llm_used": llm_used,
        "fallback_used": fallback_used,
        "failure_reason": failure_reason,
        "llm_answer": llm_answer,
        "agreement_score": agreement_score,
        "prompt": prompt,
        "qwen_response": llm_output,
        "llm_error": llm_error,
        "evidence_node_count": evidence_node_count,
        "arbitration": {
            "agreement_threshold": threshold,
            "consistency_ok": consistency_ok,
        },
    }


def _prefer_symbolic_answer(question: str) -> bool:
    """Prefer executor answer for counting, relational, and sort questions."""
    q = question.lower().strip()
    if q.startswith("how many") or q.startswith("count "):
        return True
    if any(p in q for p in ("behind", "left of", "right of", "in front of", "closest", "nearest")):
        return True
    if "sort" in q or "front to back" in q or "left to right" in q:
        return True
    return False


def _question_arbitration_class(question: str) -> str:
    if _prefer_symbolic_answer(question):
        return "symbolic-priority"
    return "neural-priority"


def _is_numeric_count_question(question: str) -> bool:
    q = question.lower().strip()
    return q.startswith("how many") or q.startswith("count ")


def _reconcile_numeric_answer(graph_answer: str, evidence_count: int, trace_dict: dict) -> str:
    """Re-derive numeric answer when it disagrees with filtered evidence size."""
    try:
        reported = int(str(graph_answer).strip())
    except (TypeError, ValueError):
        return graph_answer
    if reported != evidence_count:
        return str(evidence_count)
    steps = trace_dict.get("steps", [])
    if steps and steps[-1].get("operation") == "count":
        trace_count = steps[-1].get("result")
        if isinstance(trace_count, int) and trace_count != reported:
            return str(trace_count)
    return graph_answer


def _check_explanation_consistency(
    answer: str,
    explanation: str,
    evidence_count: int,
    question: str,
) -> tuple[bool, Optional[str]]:
    """Flag when numeric answer contradicts entity count named in explanation."""
    if not _is_numeric_count_question(question):
        return True, None
    try:
        ans_num = int(str(answer).strip())
    except (TypeError, ValueError):
        return True, None

    if ans_num != evidence_count:
        return False, f"answer={ans_num} != evidence_node_count={evidence_count}"

    expl_lower = explanation.lower()
    mentioned = len(re.findall(
        r"\b(?:large|small)\s+\w+\s+(?:cube|sphere|cylinder|ball)s?\b",
        expl_lower,
    ))
    if mentioned > 0 and ans_num != mentioned and mentioned < evidence_count:
        return False, f"answer={ans_num} but explanation mentions ~{mentioned} object(s)"

    return True, None


def _answer_agreement(graph_answer: str, llm_answer: str) -> float:
    """Token overlap plus numeric equality boost."""
    ga = graph_answer.lower().strip()
    la = llm_answer.lower().strip()
    if ga.isdigit() and la.isdigit():
        return 1.0 if ga == la else 0.0
    ga_tokens = set(ga.split())
    la_tokens = set(la.split())
    if not ga_tokens or not la_tokens:
        return 0.0
    return round(len(ga_tokens & la_tokens) / max(len(ga_tokens), len(la_tokens)), 4)


def _template_explanation(question: str, answer: str, evidence: dict) -> str:
    nodes = evidence.get("nodes", [])
    edges = evidence.get("edges", [])
    if nodes and edges:
        return (
            f"The answer is {answer}. Evidence includes {', '.join(nodes)} "
            f"connected by {', '.join(edges[:3])} relations in the scene graph."
        )
    if nodes:
        return f"The answer is {answer}, based on {', '.join(nodes)} in the scene graph."
    return f"The answer is {answer} according to graph-grounded reasoning."
