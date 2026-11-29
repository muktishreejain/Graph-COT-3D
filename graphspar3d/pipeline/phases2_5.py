"""Run Phases 06–09 (reasoning → counterfactual → graph-CoT → Qwen) on a Phase 1 scene graph."""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import load_phase_config, set_seed
from graphspar3d.core.scene_graph_io import load_scene_graph
from graphspar3d.explain.counterfactual.causal_validation import CausalValidator
from graphspar3d.pipeline_io.output_manager import OutputManager, StageDir
from graphspar3d.explain.llm.answer_generator import generate_final_answer
from graphspar3d.explain.llm.qwen_loader import load_models_yaml, load_qwen_adapter
from graphspar3d.symgrap.graph_cot import build_graph_cot
from graphspar3d.symgrap.graph_reasoner import GraphReasoner
from graphspar3d.pipeline_io.config import load_merged_config, load_perception_config, load_viz_config
from graphspar3d.pipeline_io.viz_plots import render_calibration_artifacts
from graphspar3d.psg3d.uncertainty.metrics import answer_confidence, compute_uncertainty_metrics
from graphspar3d.psg3d.uncertainty.uncertainty_estimator import UncertaintyEstimator
from graphspar3d.explain.xai.fidelity_metrics import compute_all_metrics
from graphspar3d.explain.xai.subgraph_extractor import SubgraphExtractor
from graphspar3d.explain.xai.visualization import render_evidence_graph, render_highlighted_scene_graph

logger = logging.getLogger(__name__)

DEFAULT_QUESTION = "How many objects are in the scene?"


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )


def _phase_label(stage: StageDir) -> str:
    return stage.value.split("_", 1)[0]


def _phase_dir_name(stage: StageDir) -> str:
    return stage.value


def _stub_reasoning_trace(question: str, error: str | None = None) -> dict:
    return {
        "question": question,
        "num_steps": 0,
        "steps": [],
        "status": "failed" if error else "stub",
        "error_message": error,
    }


def _stub_answer(question: str, error: str | None = None) -> dict:
    return {
        "question": question,
        "answer": "unknown",
        "status": "failed" if error else "stub",
        "error_message": error,
    }


def _stub_evidence(question: str) -> dict:
    return {
        "node_ids": [],
        "nodes": [],
        "edges": [],
        "edge_triples": [],
        "method": "none",
        "question": question,
        "status": "stub",
    }


def _stub_counterfactual_report(question: str, error: str | None = None) -> dict:
    return {
        "question": question,
        "original_answer": "unknown",
        "node_removal_tests": [],
        "edge_removal_tests": [],
        "metrics": {},
        "status": "failed" if error else "stub",
        "error_message": error,
    }


def _stub_graph_cot(question: str, error: str | None = None) -> dict:
    return {
        "question": question,
        "num_steps": 0,
        "steps": [],
        "final_answer": "unknown",
        "summary": "",
        "status": "failed" if error else "stub",
        "error_message": error,
    }


def _stub_final_answer(question: str, error: str | None = None) -> dict:
    return {
        "answer": "unknown",
        "graph_answer": "unknown",
        "confidence": 0.0,
        "explanation": error or "phase failed",
        "graph_grounded": False,
        "llm_used": False,
        "fallback_used": True,
        "failure_reason": error or "upstream_phase_failed",
        "prompt": "",
        "qwen_response": "",
        "llm_error": error,
        "question": question,
    }


def _run_phase(
    out: OutputManager,
    stage: StageDir,
    fn: Callable[[], Any],
    *,
    on_failure: Callable[[BaseException], None] | None = None,
) -> dict:
    """Execute one pipeline phase with logging, timing, and error.json on failure."""
    phase_num = _phase_label(stage)
    phase_dir = _phase_dir_name(stage)
    out.stage(stage).mkdir(parents=True, exist_ok=True)
    logger.info("[Phase %s] Started", phase_num)
    t0 = time.perf_counter()
    record: dict[str, Any] = {
        "phase_name": phase_dir,
        "status": "ok",
        "runtime": 0.0,
        "error_message": None,
    }
    try:
        result = fn()
        record["runtime"] = round(time.perf_counter() - t0, 2)
        logger.info("[Phase %s] Completed (%.2fs)", phase_num, record["runtime"])
        if isinstance(result, dict):
            record.update({k: v for k, v in result.items() if k not in record})
        return record
    except Exception as exc:
        record["status"] = "failed"
        record["runtime"] = round(time.perf_counter() - t0, 2)
        record["error_message"] = str(exc)
        out.write_phase_error(stage, exc, phase_name=phase_dir)
        logger.error("[Phase %s] Failed after %.2fs: %s", phase_num, record["runtime"], exc)
        logger.debug(traceback.format_exc())
        if on_failure is not None:
            try:
                on_failure(exc)
            except Exception as stub_exc:
                logger.warning("[Phase %s] Stub writer failed: %s", phase_num, stub_exc)
        return record


def run_phases2_5(
    scene_graph_path: Path,
    question: str,
    out: OutputManager,
    config: dict | None = None,
    use_qwen: bool = False,
    qwen_adapter=None,
) -> dict:
    """Execute Phases 06–09 sequentially into an existing run directory."""
    if config is None:
        config = load_merged_config(PROJECT_ROOT / "configs")
        phase25 = load_phase_config()
        if phase25.get("llm"):
            config.setdefault("llm", {}).update(phase25["llm"])
    models_cfg = load_models_yaml()
    set_seed(config.get("experiment", {}).get("seed", 42))

    question = question or DEFAULT_QUESTION
    for stage in (StageDir.REASONING, StageDir.COUNTERFACTUAL, StageDir.GRAPH_COT, StageDir.QWEN):
        out.stage(stage).mkdir(parents=True, exist_ok=True)

    if qwen_adapter is None and use_qwen:
        try:
            qwen_adapter = load_qwen_adapter(config, models_cfg, force=True)
        except Exception as exc:
            logger.error("Qwen load failed (continuing with graph fallback): %s", exc)
            out.write_phase_error(StageDir.QWEN, exc, phase_name="09_qwen_qwen_load")
            qwen_adapter = None

    scene_graph = load_scene_graph(scene_graph_path)
    summary: dict = {"question": question, "phases": {}, "phase_execution": []}

    masks = out.read_json(out.masks_json) if out.masks_json.exists() else None

    answer_dict: dict = _stub_answer(question)
    trace_dict: dict = _stub_reasoning_trace(question)
    evidence_dict: dict = _stub_evidence(question)

    # ── Phase 06: Reasoning + XAI evidence ───────────────────────────────────
    def _phase06() -> dict:
        nonlocal answer_dict, trace_dict, evidence_dict
        reasoner = GraphReasoner(scene_graph)
        answer_dict, trace_dict = reasoner.reason(question)
        out.write_json(trace_dict, out.reasoning_trace_json)

        extractor = SubgraphExtractor(
            method=config.get("phase3", {}).get("xai", {}).get("method", "trace_guided"),
        )
        evidence = extractor.extract(scene_graph, trace_dict)
        evidence_dict = {**evidence.to_dict(), "method": extractor.method, "question": question}
        out.write_json(evidence_dict, out.evidence_subgraph_json)

        xai_metrics = compute_all_metrics(
            full_answer=answer_dict["answer"],
            evidence_answer=answer_dict["answer"],
            complement_answer="none",
            evidence_nodes=len(evidence.node_ids),
            total_nodes=len(scene_graph.get("nodes", [])),
        )
        out.write_json(xai_metrics, out.xai_metrics_json)

        try:
            render_evidence_graph(scene_graph, evidence_dict, out.evidence_graph_png)
            render_highlighted_scene_graph(scene_graph, evidence_dict, out.highlighted_scene_graph_png)
            _render_reasoning_graph(out, trace_dict)
        except Exception as viz_exc:
            logger.warning("Phase 06 visualization failed: %s", viz_exc)

        return {
            "answer": answer_dict["answer"],
            "steps": trace_dict["num_steps"],
            "evidence_nodes": len(evidence.node_ids),
            "metrics": xai_metrics,
        }

    def _phase06_failure(exc: BaseException) -> None:
        nonlocal trace_dict, evidence_dict, answer_dict
        err = str(exc)
        trace_dict = _stub_reasoning_trace(question, err)
        evidence_dict = _stub_evidence(question)
        answer_dict = _stub_answer(question, err)
        out.write_json(trace_dict, out.reasoning_trace_json)
        out.write_json(evidence_dict, out.evidence_subgraph_json)
        out.write_json({"status": "failed", "error_message": err}, out.xai_metrics_json)

    rec06 = _run_phase(out, StageDir.REASONING, _phase06, on_failure=_phase06_failure)
    summary["phase_execution"].append(rec06)
    summary["phases"]["phase2"] = {**rec06, "status": rec06["status"]}

    # ── Phase 07: Counterfactual ─────────────────────────────────────────────
    def _phase07() -> dict:
        validator = CausalValidator(scene_graph)
        validator.run_and_save(
            question,
            answer_dict["answer"],
            evidence_dict,
            out.counterfactual_dir,
            report_path=out.counterfactual_report_json,
            plot_path=out.causal_importance_png,
        )
        return {}

    def _phase07_failure(exc: BaseException) -> None:
        out.write_json(_stub_counterfactual_report(question, str(exc)), out.counterfactual_report_json)

    rec07 = _run_phase(out, StageDir.COUNTERFACTUAL, _phase07, on_failure=_phase07_failure)
    summary["phase_execution"].append(rec07)
    summary["phases"]["phase4"] = {**rec07, "status": rec07["status"]}

    # ── Phase 08: Graph-CoT ───────────────────────────────────────────────────
    def _phase08() -> dict:
        cot_payload = build_graph_cot(trace_dict, answer_dict)
        out.write_json(cot_payload, out.graph_cot_trace_json)
        out.write_json(cot_payload, out.graph_cot_json)
        return {"num_steps": cot_payload.get("num_steps", 0)}

    def _phase08_failure(exc: BaseException) -> None:
        stub = _stub_graph_cot(question, str(exc))
        out.write_json(stub, out.graph_cot_trace_json)
        out.write_json(stub, out.graph_cot_json)

    rec08 = _run_phase(out, StageDir.GRAPH_COT, _phase08, on_failure=_phase08_failure)
    summary["phase_execution"].append(rec08)
    summary["phases"]["graph_cot"] = {**rec08, "status": rec08["status"]}

    # ── Phase 09: Uncertainty + Qwen ─────────────────────────────────────────
    def _phase09() -> dict:
        perc_cfg = load_perception_config(config)
        estimator = UncertaintyEstimator(
            detections=None,
            masks=masks,
            use_sam_score=perc_cfg.use_sam_score_in_uncertainty,
        )
        prob_graph = estimator.build_probabilistic_graph(scene_graph)
        out.write_json(prob_graph, out.probabilistic_graph_json)

        conf = answer_confidence(prob_graph, evidence_dict)
        node_confs = [n["confidence"] for n in prob_graph["nodes"]]
        unc_metrics = compute_uncertainty_metrics(node_confs, [True] * len(node_confs))
        out.write_json(unc_metrics, out.uncertainty_metrics_json)
        viz_cfg = load_viz_config(config)
        eval_dir = render_calibration_artifacts(prob_graph, viz_cfg, out.run_dir.parent)
        if eval_dir:
            out.patch_run_summary({"meta": {"eval_calibration_dir": str(eval_dir)}})

        arb_cfg = dict(config or {})
        arb_cfg["scene_graph"] = scene_graph
        final_answer = generate_final_answer(
            question,
            answer_dict["answer"],
            evidence_dict,
            trace_dict,
            confidence=conf,
            qwen_adapter=qwen_adapter,
            arbitration_config=arb_cfg,
        )
        if not use_qwen and final_answer.get("failure_reason") == "qwen_not_loaded":
            final_answer["failure_reason"] = "qwen_disabled_by_flag"
            final_answer["fallback_used"] = True
        out.write_final_answer(final_answer)
        out.write_qwen_io(final_answer)

        from graphspar3d.utils.confidence_calibration import expected_calibration_error

        node_confs = [float(n.get("confidence", 0.5)) for n in prob_graph.get("nodes", [])]
        ece, mce, bin_details = expected_calibration_error(node_confs, [True] * len(node_confs))
        out.write_json({
            "note": "Node existence confidence ECE (GT unavailable per run); use experiments/legacy/evaluate_clevr_pipeline_attr_ece.py for attribute ECE",
            "existence_ece": ece,
            "existence_mce": mce,
            "bins": bin_details,
        }, out.confidence_calibration_json)

        return {
            "answer_confidence": conf,
            "metrics": unc_metrics,
            "llm_used": final_answer.get("llm_used", False),
            "answer": final_answer.get("answer"),
        }

    def _phase09_failure(exc: BaseException) -> None:
        stub = _stub_final_answer(question, str(exc))
        out.write_json(stub, out.qwen_final_answer_json)
        out.write_qwen_io(stub)
        out.write_json({"status": "failed", "error_message": str(exc)}, out.probabilistic_graph_json)
        out.write_json({"status": "failed", "error_message": str(exc)}, out.uncertainty_metrics_json)

    rec09 = _run_phase(out, StageDir.QWEN, _phase09, on_failure=_phase09_failure)
    summary["phase_execution"].append(rec09)
    summary["phases"]["phase5"] = {**rec09, "status": rec09["status"]}

    final_answer = out.read_json(out.qwen_final_answer_json) if out.qwen_final_answer_json.exists() else _stub_final_answer(question)
    summary["final_answer"] = final_answer
    summary["llm_used"] = final_answer.get("llm_used", False)
    all_ok = all(r["status"] == "ok" for r in summary["phase_execution"])
    summary["success"] = all_ok

    out.patch_run_summary({
        "phases": summary["phases"],
        "phase_execution": summary["phase_execution"],
        "meta": {
            "question": question,
            "llm_used": final_answer.get("llm_used", False),
            "answer": final_answer.get("answer"),
            "scene_graph": str(scene_graph_path),
            "phases2_5_success": all_ok,
        },
    })

    return summary


def _render_reasoning_graph(out: OutputManager, trace_dict: dict) -> None:
    steps = trace_dict.get("steps", [])
    fig, ax = plt.subplots(figsize=(10, max(4, len(steps) * 0.6)), dpi=200)
    for i, s in enumerate(steps):
        ax.text(0.05, 1 - (i + 1) / (len(steps) + 1), f"{s['step']}. {s['description']}", fontsize=9, va="top")
    ax.set_title("Reasoning Trace", fontweight="bold")
    ax.axis("off")
    out.save_figure(fig, out.reasoning_graph_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phases 06–09 on a Phase 1 scene graph")
    parser.add_argument("--scene_graph", required=True, help="Path to scene_graph.json")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="CLEVR-style question")
    parser.add_argument("--run_dir", required=True, help="Phase 1 run directory")
    parser.add_argument("--config", default=None, help="Path to phase2_5.yaml")
    parser.add_argument("--use_qwen", action="store_true", help="Load and invoke Qwen2.5-VL")
    parser.add_argument("--log_level", default="INFO")
    args = parser.parse_args()
    _setup_logging(args.log_level)

    config = load_phase_config(Path(args.config) if args.config else None)
    if args.use_qwen:
        config.setdefault("llm", {})["load_model"] = True

    out = OutputManager.open_run(Path(args.run_dir))
    summary = run_phases2_5(
        scene_graph_path=Path(args.scene_graph),
        question=args.question,
        out=out,
        config=config,
        use_qwen=args.use_qwen,
    )
    print(json.dumps(summary, indent=2))
    sys.exit(0 if summary.get("success") else 1)


if __name__ == "__main__":
    main()
