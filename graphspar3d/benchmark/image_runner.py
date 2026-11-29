"""Run the GraphSpaR3D pipeline + reasoning for one CLEVR image."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import List, Optional

from graphspar3d.psg3d.graph.relation_probs import enrich_scene_graph_with_relation_probs

logger = logging.getLogger(__name__)


def run_perception_pipeline(
    image_path: Path,
    project_root: Path,
    *,
    device: str = "cuda",
    config_dir: Optional[Path] = None,
    clevr_config: Optional[dict] = None,
    skip_visualizations: bool = False,
    runtime_profiler=None,
) -> dict:
    """Stages 01–05 via main.run_pipeline (no per-question phases)."""
    from graphspar3d.pipeline.end_to_end import run_pipeline
    from graphspar3d.benchmark.dataset_paths import load_clevr_config
    from graphspar3d.benchmark.eval_paths import resolve_config_dir, resolve_pipeline_tmp_base

    cfg = clevr_config or load_clevr_config()
    config_dir = config_dir or resolve_config_dir(cfg)
    temp_out = resolve_pipeline_tmp_base(cfg)
    result = run_pipeline(
        image_path=image_path,
        output_base=temp_out,
        config_dir=config_dir,
        device=device,
        log_level="WARNING",
        run_phases_06_09=False,
        use_qwen=False,
        skip_visualizations=skip_visualizations,
        runtime_profiler=runtime_profiler,
    )
    run_dir = Path(result["run_dir"])
    sg_path = run_dir / "05_scene_graph" / "scene_graph.json"
    if not sg_path.exists():
        raise FileNotFoundError(f"Scene graph not produced: {sg_path}")
    with open(sg_path, encoding="utf-8") as f:
        scene_graph = json.load(f)
    return {
        "run_dir": str(run_dir),
        "scene_graph": scene_graph,
        "scene_graph_path": str(sg_path),
        "output_manager": result.get("out"),
    }


def run_extended_phases(
    run_dir: Path,
    scene_graph_path: Path,
    question: str,
    *,
    project_root: Path,
    use_qwen: bool = False,
) -> dict:
    """Phases 06–09 on pipeline run dir (Graph-CoT, counterfactual, Qwen)."""
    from graphspar3d.pipeline_io.output_manager import OutputManager
    from graphspar3d.pipeline.phases2_5 import run_phases2_5

    out = OutputManager(run_dir)
    return run_phases2_5(
        scene_graph_path=scene_graph_path,
        question=question,
        out=out,
        use_qwen=use_qwen,
    )


def copy_gate_artifacts(run_dir: Path, image_dir: Path) -> None:
    """Copy only artifacts required for gate validation (scene graph + masks meta)."""
    run_dir = Path(run_dir)
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    sg_src = run_dir / "05_scene_graph" / "scene_graph.json"
    if sg_src.is_file():
        shutil.copy2(sg_src, image_dir / "scene_graph.json")
    for rel in ("01_masks/masks.json", "05_scene_graph/scene_graph.json"):
        src = run_dir / rel
        if src.is_file():
            dst = image_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def copy_phase_artifacts(run_dir: Path, image_dir: Path) -> None:
    """Copy all phase artifacts (01-08) plus 09_answer into per-image eval folder."""
    from graphspar3d.benchmark.eval_outputs import copy_all_phase_artifacts

    copy_all_phase_artifacts(run_dir, image_dir)


def enrich_graph(scene_graph: dict, *, probabilistic: bool) -> dict:
    if not probabilistic:
        return scene_graph
    return enrich_scene_graph_with_relation_probs(scene_graph)


def answer_questions(
    scene_graph: dict,
    questions: List[dict],
    *,
    probabilistic: bool = False,
    gt_scene_graph: Optional[dict] = None,
    log_questions: bool = True,
) -> List[dict]:
    from graphspar3d.benchmark.answer_matcher import normalize_answer
    from graphspar3d.benchmark.question_types import classify_question_type
    from graphspar3d.symgrap.graph_reasoner import GraphReasoner
    from graphspar3d.symgrap.spatial_program import execute_spatial_program

    if probabilistic:
        from graphspar3d.symgrap.probabilistic_executor import ProbabilisticGraphExecutor
        from graphspar3d.symgrap.query_parser import parse_question

        results = []
        for qrec in questions:
            question = qrec["question"]
            qtype = classify_question_type(question, qrec.get("program"))
            trace = __import__("graphspar3d.symgrap.reasoning_trace", fromlist=["ReasoningTrace"]).ReasoningTrace(question)
            ast = parse_question(question)
            executor = ProbabilisticGraphExecutor(scene_graph, trace=trace)
            raw = executor.execute(ast)
            from graphspar3d.symgrap.answer_generator import build_answer_payload
            trace_dict = trace.to_dict()
            trace_dict["answer_confidence"] = executor.path_confidence
            ans = build_answer_payload(question, raw, trace_dict)
            results.append({
                "question_index": qrec.get("question_index"),
                "question": question,
                "question_type": qtype,
                "prediction": normalize_answer(ans["answer"]),
                "raw_prediction": ans["answer"],
                "confidence": ans.get("confidence"),
                "reasoning_trace": trace_dict,
                "compiled_program": trace_dict.get("compiled_program"),
            })
        return results

    reasoner = GraphReasoner(scene_graph)
    results = []
    for qrec in questions:
        question = qrec["question"]
        qtype = qrec.get("category") or classify_question_type(question, qrec.get("program"))
        if log_questions:
            logger.info("[INFO] Processing question: %s", question[:80])
        if qrec.get("program"):
            answer_dict, trace_dict = reasoner.reason(question, gold_program=qrec["program"])
        else:
            answer_dict, trace_dict = reasoner.reason(question)
        pred = normalize_answer(answer_dict["answer"])
        if log_questions:
            logger.info("[INFO] Prediction: %s", pred)
        entry = {
            "qid": qrec.get("qid"),
            "question_index": qrec.get("question_index"),
            "question": question,
            "question_type": qtype,
            "category": qrec.get("category"),
            "prediction": pred,
            "raw_prediction": answer_dict["answer"],
            "confidence": answer_dict.get("confidence"),
            "reasoning_trace": trace_dict,
            "compiled_program": trace_dict.get("compiled_program"),
        }
        if gt_scene_graph is not None and qrec.get("program"):
            gt_raw = execute_spatial_program(gt_scene_graph, qrec["program"])
            entry["gt_scene_graph_answer"] = normalize_answer(str(gt_raw))
        results.append(entry)
    return results


def save_image_artifacts(
    image_dir: Path,
    image_path: Path,
    scene_graph: dict,
    predictions: List[dict],
    *,
    copy_image: bool = True,
) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    if copy_image and image_path.exists():
        shutil.copy2(image_path, image_dir / "image.png")
    with open(image_dir / "scene_graph.json", "w", encoding="utf-8") as f:
        json.dump(scene_graph, f, indent=2)
    with open(image_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump({"predictions": predictions}, f, indent=2)
    traces = [p.get("reasoning_trace", {}) for p in predictions]
    with open(image_dir / "reasoning_trace.json", "w", encoding="utf-8") as f:
        json.dump({"questions": len(traces), "traces": traces}, f, indent=2)
    answer_dir = image_dir / "09_answer"
    answer_dir.mkdir(parents=True, exist_ok=True)
    for name in ("predictions.json", "reasoning_trace.json", "scene_graph.json"):
        src = image_dir / name
        if src.is_file():
            shutil.copy2(src, answer_dir / name)
