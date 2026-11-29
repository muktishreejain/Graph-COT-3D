"""Validate Qwen invocation with multiple CLEVR-style questions."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import load_phase_config, write_json
from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.explain.llm.qwen_loader import load_models_yaml, load_qwen_adapter
from graphspar3d.pipeline.phases2_5 import run_phases2_5

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS = [
    "What color is the large purple cube?",
    "What is left of the large blue cylinder?",
    "What object is behind the small brown cube?",
]


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )


def _find_latest_run(outputs_dir: Path) -> Path | None:
    runs = sorted(outputs_dir.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0] if runs else None


def run_validation(
    run_dir: Path,
    questions: list[str],
    output_dir: Path,
    use_qwen: bool = True,
) -> dict:
    """Run each question and collect Qwen validation artifacts."""
    config = load_phase_config()
    models_cfg = load_models_yaml()
    config.setdefault("llm", {})["load_model"] = use_qwen

    qwen_adapter = load_qwen_adapter(config, models_cfg, force=use_qwen) if use_qwen else None
    scene_graph = run_dir / "05_scene_graph" / "scene_graph.json"
    if not scene_graph.exists():
        raise FileNotFoundError(scene_graph)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for i, question in enumerate(questions):
        q_dir = output_dir / f"q{i:02d}"
        t0 = time.perf_counter()
        q_out = OutputManager.open_run(q_dir)
        summary = run_phases2_5(
            scene_graph_path=scene_graph,
            question=question,
            out=q_out,
            config=config,
            use_qwen=use_qwen,
            qwen_adapter=qwen_adapter,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        fa = summary.get("final_answer", {})
        entry = {
            "question": question,
            "answer": fa.get("answer"),
            "llm_used": fa.get("llm_used", False),
            "time_s": elapsed,
            "output_dir": str(q_dir),
        }
        results.append(entry)

        if fa.get("llm_used"):
            src = q_dir / "06_reasoning" / "reasoning_trace.json"
            if src.exists():
                shutil.copy2(src, output_dir / f"reasoning_trace_q{i:02d}.json")
            for name in ("qwen_io.json", "final_answer.json"):
                src = q_dir / "09_qwen" / name
                if src.exists():
                    shutil.copy2(src, output_dir / name.replace(".json", f"_q{i:02d}.json"))

    # Copy best llm_used=true example to canonical names
    best = next((r for r in results if r["llm_used"]), results[0] if results else None)
    if best:
        best_dir = Path(best["output_dir"])
        for src_name, dst_name in [
            (best_dir / "06_reasoning" / "reasoning_trace.json", output_dir / "reasoning_trace.json"),
            (best_dir / "09_qwen" / "qwen_io.json", output_dir / "qwen_io.json"),
            (best_dir / "09_qwen" / "final_answer.json", output_dir / "final_answer.json"),
        ]:
            if src_name.exists():
                shutil.copy2(src_name, dst_name)

    report = {
        "run_dir": str(run_dir),
        "qwen_available": bool(qwen_adapter and qwen_adapter.available),
        "questions": results,
        "any_llm_used": any(r["llm_used"] for r in results),
        "all_llm_used": all(r["llm_used"] for r in results),
    }
    write_json(report, output_dir / "validation_report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen validation suite")
    parser.add_argument("--run_dir", default=None, help="Phase 1 run directory")
    parser.add_argument("--output_dir", default="outputs/qwen_validation")
    parser.add_argument("--questions", nargs="*", default=None)
    parser.add_argument("--no_qwen", action="store_true")
    parser.add_argument("--log_level", default="INFO")
    args = parser.parse_args()
    _setup_logging(args.log_level)

    run_dir = Path(args.run_dir) if args.run_dir else _find_latest_run(PROJECT_ROOT / "outputs")
    if run_dir is None or not run_dir.exists():
        raise SystemExit("No run_dir found. Run Phase 1 first or pass --run_dir.")

    questions = args.questions or DEFAULT_QUESTIONS
    report = run_validation(
        run_dir=run_dir,
        questions=questions,
        output_dir=PROJECT_ROOT / args.output_dir,
        use_qwen=not args.no_qwen,
    )
    print(json.dumps(report, indent=2))
    sys.exit(0 if report.get("any_llm_used") else 1)


if __name__ == "__main__":
    main()
