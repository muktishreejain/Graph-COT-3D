"""High-level graph reasoner orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

from graphspar3d.core.reproducibility import write_json
from graphspar3d.core.scene_graph_io import load_scene_graph
from graphspar3d.symgrap.answer_generator import build_answer_payload
from graphspar3d.symgrap.graph_executor import GraphExecutor
from graphspar3d.symgrap.query_parser import (
    ast_to_program_str,
    lemmatize_question_tokens,
    parse_question,
    validate_program_completeness,
)
from graphspar3d.symgrap.reasoning_trace import ReasoningTrace

logger = logging.getLogger(__name__)


class GraphReasoner:
    """Question + scene_graph.json → answer + reasoning trace."""

    def __init__(self, scene_graph: dict):
        self.scene_graph = scene_graph

    @classmethod
    def from_file(cls, path: Path) -> "GraphReasoner":
        return cls(load_scene_graph(path))

    def reason(
        self,
        question: str,
        *,
        gold_program: Optional[list] = None,
    ) -> Tuple[dict, dict]:
        """
        Run graph-grounded reasoning.

        If gold_program is provided, execute the CLEVR gold functional program
        (perception+executor upper bound) instead of our English parser.
        """
        if gold_program is not None:
            return self._reason_gold_program(question, gold_program)

        trace = ReasoningTrace(question)
        ast = parse_question(question)
        report = ast.params.get("_compile_report") or validate_program_completeness(question, ast)
        program_str = ast_to_program_str(ast)
        tokens = lemmatize_question_tokens(question)
        logger.info("Lemmatized tokens: %s", tokens)
        logger.info("Compiled program: %s", program_str)
        logger.info(
            "Completeness: incomplete=%s unconsumed=%s",
            report.program_incomplete,
            report.unconsumed_tokens,
        )

        executor_ref: Optional[GraphExecutor] = None
        if report.program_incomplete:
            logger.warning(
                "Program incomplete — refusing execution (unconsumed=%s)",
                report.unconsumed_tokens,
            )
            raw_result = "cannot compile"
        else:
            executor_ref = GraphExecutor(self.scene_graph, trace=trace)
            raw_result = executor_ref.execute(ast)

        trace_dict = trace.to_dict()
        trace_dict["compiled_program"] = program_str
        trace_dict["lemmatized_tokens"] = tokens
        trace_dict["program_incomplete"] = bool(
            report.program_incomplete
            or (executor_ref is not None and executor_ref.program_incomplete)
        )
        trace_dict["unconsumed_tokens"] = list(report.unconsumed_tokens)
        trace_dict["ambiguous_referent"] = (
            executor_ref.ambiguous_referent if executor_ref else False
        )
        if executor_ref and executor_ref.ambiguous_candidates:
            trace_dict["ambiguous_candidates"] = executor_ref.ambiguous_candidates
        if executor_ref:
            trace_dict["answer_confidence"] = executor_ref.path_confidence
            if executor_ref.confidence_notes:
                trace_dict["confidence_notes"] = list(executor_ref.confidence_notes)
        if executor_ref and executor_ref.audit_pipeline:
            trace_dict["reasoning_audit"] = dict(executor_ref.audit_pipeline)
            for key in (
                "step1_result",
                "step2_result",
                "intersection",
                "final_relate_result",
                "final_answer_nodes",
            ):
                if key in executor_ref.audit_pipeline:
                    trace_dict[key] = executor_ref.audit_pipeline[key]

        answer_dict = build_answer_payload(
            question,
            raw_result,
            trace_dict,
            ambiguous_referent=trace_dict["ambiguous_referent"],
            program_incomplete=trace_dict["program_incomplete"],
            compile_report=report,
        )
        logger.info(
            "Q: %s → A: %s (%d steps, program=%s, ambiguous=%s, incomplete=%s)",
            question,
            answer_dict["answer"],
            trace_dict["num_steps"],
            program_str,
            trace_dict["ambiguous_referent"],
            trace_dict["program_incomplete"],
        )
        return answer_dict, trace_dict

    def _reason_gold_program(self, question: str, program: list) -> Tuple[dict, dict]:
        from graphspar3d.symgrap.clevr_gold_program import execute_clevr_gold_program, gold_program_str
        from graphspar3d.symgrap.spatial_program import is_spatial_program, spatial_program_str

        trace = ReasoningTrace(question)
        raw_result = execute_clevr_gold_program(self.scene_graph, program, trace=trace)
        program_str = spatial_program_str(program) if is_spatial_program(program) else gold_program_str(program)
        trace_dict = trace.to_dict()
        trace_dict["compiled_program"] = program_str
        trace_dict["gold_program"] = True
        trace_dict["program_incomplete"] = False
        trace_dict["lemmatized_tokens"] = lemmatize_question_tokens(question)
        answer_dict = build_answer_payload(
            question,
            raw_result,
            trace_dict,
            program_incomplete=False,
        )
        logger.info("Q (gold): %s → A: %s program=%s", question, answer_dict["answer"], program_str)
        return answer_dict, trace_dict

    def run_and_save(
        self,
        question: str,
        output_dir: Path,
    ) -> Tuple[Path, Path]:
        output_dir = Path(output_dir)
        answer_dict, trace_dict = self.reason(question)
        answer_path = write_json(answer_dict, output_dir / "answer.json")
        trace_path = write_json(trace_dict, output_dir / "reasoning_trace.json")
        return answer_path, trace_path
