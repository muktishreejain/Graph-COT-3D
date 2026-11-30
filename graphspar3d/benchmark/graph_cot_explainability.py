"""Graph-CoT explainability metrics (no LLM, no QA accuracy comparison).

Evaluates whether Graph-CoT faithfully explains the symbolic executor's reasoning
over OUR generated scene graph. Never uses CLEVR GT scene JSON or GT programs.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from graphspar3d.benchmark.answer_matcher import answers_match, normalize_answer
from graphspar3d.symgrap.graph_cot import build_graph_cot

SPATIAL_RELS = frozenset({
    "left_of", "right_of", "front_of", "behind", "occludes", "occluded_by",
})
COLORS = frozenset({"gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"})
SHAPES = frozenset({"cube", "sphere", "cylinder"})
SIZES = frozenset({"large", "small"})
TERMINAL_OPS = frozenset({
    "count", "exist", "query_label", "query_label_single",
    "count_visibility_gained", "exist_visibility_gained",
    "query_visibility_gained_single", "query_most_occluded", "count_scene_occluded",
})


def _parse_node_set(desc: str) -> List[str]:
    desc = (desc or "").strip()
    if not desc or desc == "set()":
        return []
    try:
        val = ast.literal_eval(desc)
        if isinstance(val, (set, list, tuple)):
            return sorted(str(x) for x in val)
    except (ValueError, SyntaxError):
        pass
    return sorted(re.findall(r"obj_\d+", desc))


def _node_label(n: dict) -> str:
    parts = [str(n.get(k, "")).strip() for k in ("size", "color", "shape") if n.get(k)]
    return " ".join(parts) if parts else str(n.get("label", "unknown"))


def graph_node_ids(sg: dict) -> Set[str]:
    return {n["id"] for n in sg.get("nodes", []) if n.get("id")}


def graph_edges(sg: dict) -> Set[Tuple[str, str, str]]:
    out: Set[Tuple[str, str, str]] = set()
    for e in sg.get("edges", []):
        rel = e.get("relation", "")
        if rel in SPATIAL_RELS:
            out.add((e.get("source", ""), rel, e.get("target", "")))
    return out


def is_executable_operation(op: str) -> bool:
    if op in ("scene", "unique", "count", "exist", "counterfactual_remove"):
        return True
    if op.startswith(("filter_", "relate_", "query_", "count_", "exist_")):
        return True
    return op in TERMINAL_OPS


def parse_compiled_program(compiled: str) -> List[str]:
    return [s.strip() for s in (compiled or "").split("->") if s.strip()]


def extract_trace_answer(trace: dict, sg: dict) -> Optional[str]:
    """Replay answer implied by the reasoning trace final step."""
    steps = trace.get("steps", []) if trace else []
    if not steps:
        return None
    node_by_id = {n["id"]: n for n in sg.get("nodes", [])}
    last = steps[-1]
    op = last.get("operation", "")
    desc = str(last.get("description", "")).strip()

    if op in ("count", "count_visibility_gained", "count_scene_occluded"):
        return desc if desc.isdigit() or desc.lstrip("-").isdigit() else None
    if op == "exist" or op.startswith("exist_"):
        d = desc.lower()
        if d in ("true", "yes"):
            return "yes"
        if d in ("false", "no"):
            return "no"
    if op.startswith("query_label") or op.startswith("query_visibility"):
        if desc.lower() == "none":
            return "none"
        if desc and not desc.startswith("{"):
            return normalize_answer(desc)
        nodes = _parse_node_set(desc)
        if len(nodes) == 1 and nodes[0] in node_by_id:
            return normalize_answer(_node_label(node_by_id[nodes[0]]))
        if len(nodes) > 1:
            labels = [normalize_answer(_node_label(node_by_id[n])) for n in nodes if n in node_by_id]
            return "; ".join(labels) if labels else None
    if op == "query_most_occluded":
        return normalize_answer(desc) if desc else "none"
    return normalize_answer(desc) if desc else None


def replay_program_answer(sg: dict, compiled_program: str) -> Optional[str]:
    """Re-execute compiled program on OUR scene graph (symbolic replay)."""
    ops = parse_compiled_program(compiled_program)
    if not ops:
        return None
    try:
        from graphspar3d.symgrap.spatial_program import execute_spatial_program
        program = [{"function": op} for op in ops]
        raw = execute_spatial_program(sg, program)
        return normalize_answer(str(raw))
    except Exception:
        return None


def build_graph_cot_payload(trace: dict, symbolic_answer: str, confidence: Optional[float] = None) -> dict:
    """Graph-CoT from trace + symbolic answer (never modifies answer)."""
    return build_graph_cot(trace, {"answer": symbolic_answer, "confidence": confidence})


def serialize_scene_graph_text(sg: dict, max_nodes: int = 6) -> str:
    """Short text snippet of scene graph for figures."""
    lines = ["Objects:"]
    for n in sorted(sg.get("nodes", []), key=lambda x: x.get("id", ""))[:max_nodes]:
        lines.append(f"  {n.get('id')}: {_node_label(n)}")
    lines.append("Relations:")
    shown = 0
    for e in sg.get("edges", []):
        if e.get("relation") not in SPATIAL_RELS:
            continue
        lines.append(f"  {e.get('source')} {e.get('relation')} {e.get('target')}")
        shown += 1
        if shown >= 8:
            break
    return "\n".join(lines)


def format_structured_cot_snippet(cot: dict, max_steps: int = 5) -> str:
    lines = []
    for s in cot.get("steps", [])[:max_steps]:
        op = s.get("operation", "step")
        thought = s.get("thought", s.get("description", ""))
        lines.append(f"{op} -> {thought}")
    if cot.get("final_answer") is not None:
        lines.append(f"Answer: {cot['final_answer']}")
    return "\n".join(lines)


@dataclass
class GroundingScores:
    node_rate: float = 1.0
    relation_rate: float = 1.0
    attribute_rate: float = 1.0
    missing_nodes: List[str] = field(default_factory=list)
    missing_relations: List[str] = field(default_factory=list)
    missing_attributes: List[str] = field(default_factory=list)


def score_graph_grounding(trace: dict, sg: dict) -> GroundingScores:
    node_ids = graph_node_ids(sg)
    edges = graph_edges(sg)
    node_by_id = {n["id"]: n for n in sg.get("nodes", [])}
    steps = trace.get("steps", []) if trace else []

    node_checks = node_hits = 0
    rel_checks = rel_hits = 0
    attr_checks = attr_hits = 0
    missing_nodes: List[str] = []
    missing_relations: List[str] = []
    missing_attributes: List[str] = []

    prev_anchor: List[str] = []
    for s in steps:
        op = s.get("operation", "")
        desc = str(s.get("description", ""))

        refs = _parse_node_set(desc) if ("{" in desc or "obj_" in desc) else []
        for nid in refs:
            node_checks += 1
            if nid in node_ids:
                node_hits += 1
            else:
                missing_nodes.append(nid)

        if op.startswith("filter_"):
            tokens = op.replace("filter_", "").split("_")
            for tok in tokens:
                t = tok.lower()
                if t in COLORS | SHAPES | SIZES:
                    attr_checks += 1
                    matched = any(
                        str(node_by_id[n].get("color", "")).lower() == t
                        or str(node_by_id[n].get("shape", "")).lower() == t
                        or str(node_by_id[n].get("size", "")).lower() == t
                        for n in node_ids if n in node_by_id
                    )
                    if matched:
                        attr_hits += 1
                    else:
                        missing_attributes.append(t)

        if op.startswith("relate_") and prev_anchor and refs:
            rel = op.replace("relate_", "")
            anchor = prev_anchor[0] if len(prev_anchor) == 1 else None
            if anchor:
                for tgt in refs:
                    rel_checks += 1
                    if (anchor, rel, tgt) in edges or (tgt, rel, anchor) in edges:
                        rel_hits += 1
                    else:
                        missing_relations.append(f"{anchor}-{rel}->{tgt}")

        if refs:
            prev_anchor = refs
        elif op.startswith("filter_") or op == "unique":
            prev_anchor = refs

    def _rate(hits: int, checks: int) -> float:
        return 1.0 if checks == 0 else hits / checks

    return GroundingScores(
        node_rate=_rate(node_hits, node_checks),
        relation_rate=_rate(rel_hits, rel_checks),
        attribute_rate=_rate(attr_hits, attr_checks),
        missing_nodes=missing_nodes,
        missing_relations=missing_relations,
        missing_attributes=missing_attributes,
    )


def score_step_correctness(trace: dict) -> Tuple[float, bool]:
    """Fraction of trace operations matching compiled program sequence."""
    steps = trace.get("steps", []) if trace else []
    expected = parse_compiled_program(trace.get("compiled_program", ""))
    actual = [s.get("operation", "") for s in steps]
    if not expected:
        return (1.0 if not actual else 0.0), bool(actual)
    if actual == expected:
        return 1.0, True
    matches = sum(1 for a, e in zip(actual, expected) if a == e)
    denom = max(len(expected), len(actual))
    return matches / denom if denom else 1.0, actual == expected


def score_trace_completeness(trace: dict, category: str) -> bool:
    """Trace has required terminal op and is not marked incomplete."""
    if trace.get("program_incomplete"):
        return False
    ops = [s.get("operation", "") for s in trace.get("steps", [])]
    if not ops:
        return False
    if not any(op in TERMINAL_OPS or op.startswith(("query_", "count_", "exist_")) for op in ops):
        return False
    expected = parse_compiled_program(trace.get("compiled_program", ""))
    if expected and not all(e in ops for e in expected):
        return False
    cat = (category or "").lower()
    if "multi_hop" in cat:
        relate_count = sum(1 for op in ops if op.startswith("relate_"))
        if relate_count < 2:
            return False
    if "counterfactual" in cat and "counterfactual_remove" not in ops:
        return False
    return True


def score_executable_trace(trace: dict) -> bool:
    steps = trace.get("steps", []) if trace else []
    if not steps:
        return False
    return all(is_executable_operation(s.get("operation", "")) for s in steps)


def infer_executor_error_type(
    *,
    category: str,
    ground_truth: str,
    prediction: str,
    trace: dict,
    grounding: GroundingScores,
) -> str:
    """Heuristic error type when symbolic executor != GT (for localization eval)."""
    if grounding.missing_nodes:
        return "missing_node"
    cat = (category or "").lower()
    g, p = normalize_answer(ground_truth), normalize_answer(prediction)
    if g.isdigit() or p.isdigit() or "count" in cat:
        return "wrong_count"
    if "counterfactual" in cat:
        return "wrong_counterfactual"
    if "occlusion" in cat:
        return "wrong_occlusion"
    if "multi_hop" in cat:
        return "wrong_traversal"
    steps = trace.get("steps", [])
    for s in steps:
        if s.get("operation", "").startswith("filter_"):
            nodes = _parse_node_set(str(s.get("description", "")))
            if not nodes:
                return "wrong_anchor"
    if "single_hop" in cat:
        return "wrong_anchor"
    return "incorrect_reasoning"


def localize_error_from_cot(trace: dict, grounding: GroundingScores, category: str) -> str:
    """Error type indicated by Graph-CoT / trace structure."""
    if grounding.missing_nodes:
        return "missing_node"
    if grounding.missing_relations:
        return "wrong_traversal"
    if trace.get("program_incomplete"):
        return "reasoning_chain_error"
    steps = trace.get("steps", [])
    for s in steps:
        op = s.get("operation", "")
        if op.startswith("filter_"):
            if not _parse_node_set(str(s.get("description", ""))):
                return "wrong_anchor"
        if op.startswith("relate_"):
            desc = str(s.get("description", ""))
            if desc.strip() == "set()" and "count" not in (category or ""):
                return "wrong_traversal"
    cat = (category or "").lower()
    if "count" in cat or any(s.get("operation") == "count" for s in steps):
        return "wrong_count"
    if "counterfactual" in cat:
        return "wrong_counterfactual"
    if "occlusion" in cat:
        return "wrong_occlusion"
    if "multi_hop" in cat:
        return "wrong_traversal"
    return "wrong_anchor"


@dataclass
class ExplainabilityRecord:
    qid: str
    image_filename: str
    category: str
    symbolic_answer: str
    replay_trace_answer: Optional[str]
    replay_program_answer: Optional[str]
    graph_cot_final_answer: Optional[str]
    symbolic_agreement: bool
    executable_trace: bool
    step_correctness: float
    trace_complete: bool
    faithful: bool
    node_grounding: float
    relation_grounding: float
    attribute_grounding: float
    executor_correct: bool
    error_localization_match: Optional[bool]
    inferred_error: Optional[str]
    localized_error: Optional[str]

    def to_dict(self) -> dict:
        return {
            "qid": self.qid,
            "image_filename": self.image_filename,
            "category": self.category,
            "symbolic_answer": self.symbolic_answer,
            "replay_trace_answer": self.replay_trace_answer,
            "replay_program_answer": self.replay_program_answer,
            "graph_cot_final_answer": self.graph_cot_final_answer,
            "symbolic_agreement": self.symbolic_agreement,
            "executable_trace": self.executable_trace,
            "step_correctness": round(self.step_correctness, 4),
            "trace_complete": self.trace_complete,
            "faithful": self.faithful,
            "node_grounding": round(self.node_grounding, 4),
            "relation_grounding": round(self.relation_grounding, 4),
            "attribute_grounding": round(self.attribute_grounding, 4),
            "executor_correct": self.executor_correct,
            "error_localization_match": self.error_localization_match,
            "inferred_error": self.inferred_error,
            "localized_error": self.localized_error,
        }


def evaluate_question_explainability(
    *,
    qid: str,
    image_filename: str,
    category: str,
    ground_truth: str,
    symbolic_answer: str,
    confidence: Optional[float],
    trace: dict,
    scene_graph: dict,
) -> ExplainabilityRecord:
    """Evaluate Graph-CoT explainability for one question (no LLM)."""
    cot = build_graph_cot_payload(trace, symbolic_answer, confidence)
    replay_trace = extract_trace_answer(trace, scene_graph)
    compiled = trace.get("compiled_program", "")
    replay_prog = replay_program_answer(scene_graph, compiled)

    # Symbolic agreement: replayed CoT/program matches executor answer
    sym_ans = normalize_answer(symbolic_answer)
    agree_trace = replay_trace is not None and answers_match(replay_trace, sym_ans)
    agree_prog = replay_prog is not None and answers_match(replay_prog, sym_ans)
    symbolic_agreement = agree_trace or agree_prog

    grounding = score_graph_grounding(trace, scene_graph)
    step_corr, _ = score_step_correctness(trace)
    executable = score_executable_trace(trace)
    complete = score_trace_completeness(trace, category)

    cot_final = cot.get("final_answer")
    faithful = cot_final is not None and answers_match(str(cot_final), sym_ans)

    executor_correct = answers_match(sym_ans, ground_truth)
    inferred_err = localized_err = loc_match = None
    if not executor_correct:
        inferred_err = infer_executor_error_type(
            category=category,
            ground_truth=ground_truth,
            prediction=symbolic_answer,
            trace=trace,
            grounding=grounding,
        )
        localized_err = localize_error_from_cot(trace, grounding, category)
        loc_match = inferred_err == localized_err

    return ExplainabilityRecord(
        qid=qid,
        image_filename=image_filename,
        category=category,
        symbolic_answer=sym_ans,
        replay_trace_answer=replay_trace,
        replay_program_answer=replay_prog,
        graph_cot_final_answer=str(cot_final) if cot_final is not None else None,
        symbolic_agreement=symbolic_agreement,
        executable_trace=executable,
        step_correctness=step_corr,
        trace_complete=complete,
        faithful=faithful,
        node_grounding=grounding.node_rate,
        relation_grounding=grounding.relation_rate,
        attribute_grounding=grounding.attribute_rate,
        executor_correct=executor_correct,
        error_localization_match=loc_match,
        inferred_error=inferred_err,
        localized_error=localized_err,
    )


def aggregate_explainability_metrics(records: List[ExplainabilityRecord]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}

    def _rate(attr: str) -> float:
        return sum(1 for r in records if getattr(r, attr)) / n

    def _mean(attr: str) -> float:
        return sum(getattr(r, attr) for r in records) / n

    failed = [r for r in records if not r.executor_correct]
    loc_hits = [r for r in failed if r.error_localization_match is True]
    loc_rate = len(loc_hits) / len(failed) if failed else 1.0

    return {
        "n": n,
        "symbolic_agreement": round(_rate("symbolic_agreement"), 4),
        "executable_traces": round(_rate("executable_trace"), 4),
        "node_grounding": round(_mean("node_grounding"), 4),
        "relation_grounding": round(_mean("relation_grounding"), 4),
        "attribute_grounding": round(_mean("attribute_grounding"), 4),
        "step_correctness": round(_mean("step_correctness"), 4),
        "trace_completeness": round(_rate("trace_complete"), 4),
        "faithfulness": round(_rate("faithful"), 4),
        "error_localization": round(loc_rate, 4),
        "executor_qa_accuracy": round(_rate("executor_correct"), 4),
        "symbolic_failures": len(failed),
    }


PAPER_METRIC_ROWS = (
    ("symbolic_agreement", "Symbolic Agreement"),
    ("executable_traces", "Executable Traces"),
    ("node_grounding", "Node Grounding"),
    ("relation_grounding", "Relation Grounding"),
    ("attribute_grounding", "Attribute Grounding"),
    ("step_correctness", "Step Correctness"),
    ("trace_completeness", "Trace Completeness"),
    ("faithfulness", "Faithfulness"),
    ("error_localization", "Error Localization"),
)
