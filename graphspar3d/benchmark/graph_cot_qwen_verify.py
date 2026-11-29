"""Qwen verification layer for Graph-CoT (explainability only — never changes answers)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from graphspar3d.benchmark.answer_matcher import normalize_answer
from graphspar3d.benchmark.graph_cot_explainability import (
    build_graph_cot_payload,
    format_structured_cot_snippet,
    serialize_scene_graph_text,
)

PROMPT_PATH = Path(__file__).resolve().parents[1] / "explain" / "prompts" / "graph_cot_verify.txt"


@dataclass
class QwenVerificationResult:
    explanation: str
    verification_valid: Optional[bool]
    confidence: Optional[float]
    parse_ok: bool
    raw_response: str

    def to_dict(self) -> dict:
        return {
            "explanation": self.explanation,
            "verification_valid": self.verification_valid,
            "confidence": self.confidence,
            "parse_ok": self.parse_ok,
        }


def load_verify_prompt_template() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def build_verify_prompt(
    question: str,
    scene_graph: dict,
    trace: dict,
    symbolic_answer: str,
    confidence: Optional[float] = None,
) -> str:
    cot = build_graph_cot_payload(trace, symbolic_answer, confidence)
    template = load_verify_prompt_template()
    return (
        template.replace("{question}", question)
        .replace("{scene_graph}", serialize_scene_graph_text(scene_graph, max_nodes=5))
        .replace("{graph_cot}", format_structured_cot_snippet(cot, max_steps=6))
        .replace("{symbolic_answer}", normalize_answer(symbolic_answer))
    )


def parse_verify_response(text: str) -> Tuple[str, Optional[bool], Optional[float], bool]:
    """Return (explanation, verification_valid, confidence, parse_ok)."""
    if not text:
        return "", None, None, False

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)

    candidates: List[str] = []
    if cleaned:
        candidates.append(cleaned)
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(text[start : i + 1])
                start = -1

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            expl = str(obj.get("explanation", "")).strip()
            vv = obj.get("verification_valid")
            vv = bool(vv) if isinstance(vv, bool) else None
            conf = obj.get("confidence")
            conf = float(conf) if isinstance(conf, (int, float)) else None
            if conf is not None:
                conf = max(0.0, min(1.0, conf))
            if expl or vv is not None or conf is not None:
                return expl, vv, conf, True
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    m = re.search(r'"explanation"\s*:\s*"([^"]*)"', text)
    if m:
        return m.group(1).strip(), None, None, False
    return text.strip()[:200], None, None, False


def run_qwen_verification(
    adapter,
    question: str,
    scene_graph: dict,
    trace: dict,
    symbolic_answer: str,
    executor_confidence: Optional[float] = None,
    max_new_tokens: int = 128,
) -> QwenVerificationResult:
    """
    Graph-CoT Trace → Qwen → Explanation / Verification / Confidence.

    The symbolic_answer is passed through unchanged; Qwen never replaces it.
    """
    prompt = build_verify_prompt(question, scene_graph, trace, symbolic_answer, executor_confidence)
    raw = adapter.generate(prompt, max_new_tokens=max_new_tokens)
    expl, vv, conf, ok = parse_verify_response(raw)
    return QwenVerificationResult(
        explanation=expl,
        verification_valid=vv,
        confidence=conf,
        parse_ok=ok,
        raw_response=raw,
    )


def aggregate_verification_metrics(records: list) -> dict:
    """Aggregate Qwen verification stats vs structural faithfulness."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    parse_ok = sum(1 for r in records if r.get("qwen_parse_ok"))
    qwen_valid = sum(1 for r in records if r.get("qwen_verification_valid") is True)
    faithful = sum(1 for r in records if r.get("structurally_faithful"))
    agree = sum(
        1 for r in records
        if r.get("qwen_verification_valid") is not None
        and r.get("structurally_faithful") is not None
        and bool(r["qwen_verification_valid"]) == bool(r["structurally_faithful"])
    )
    confs = [r["qwen_confidence"] for r in records if r.get("qwen_confidence") is not None]
    return {
        "n": n,
        "parse_success_rate": round(parse_ok / n, 4),
        "qwen_verification_valid_rate": round(qwen_valid / n, 4),
        "structural_faithfulness_rate": round(faithful / n, 4),
        "verification_alignment_rate": round(agree / n, 4),
        "mean_qwen_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "symbolic_answer_unchanged": True,
    }
