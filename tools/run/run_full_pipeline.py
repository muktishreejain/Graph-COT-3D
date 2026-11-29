"""Run Phase 1 + Phases 2–5 end-to-end with unified output layout."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.core.reproducibility import load_phase_config
from graphspar3d.pipeline_io.config import load_merged_config
from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.explain.llm.qwen_loader import load_models_yaml, load_qwen_adapter
from graphspar3d.pipeline.phases2_5 import run_phases2_5
from graphspar3d.utils.checkpoint_paths import validate_all_checkpoints


logger = logging.getLogger(__name__)


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )


def run_full_pipeline(
    image_path: Path | None,
    question: str,
    output_base: Path,
    config_dir: Path,
    device: str = "cuda",
    use_qwen: bool = True,
    out: OutputManager | None = None,
    skip_phase1: bool = False,
    viz_mode: str | None = None,
    shape_checkpoint: Path | None = None,
) -> dict:
    """Execute Phase 1 (optional) then Phases 2–5 into a single run directory."""
    config = load_merged_config(config_dir)
    phase25 = load_phase_config()
    if phase25.get("llm"):
        config.setdefault("llm", {}).update(phase25["llm"])
    config.setdefault("experiment", {}).update(phase25.get("experiment", {}))
    if viz_mode:
        config.setdefault("viz", {})["mode"] = viz_mode
    models_cfg = load_models_yaml()
    t_all = time.perf_counter()
    stage_times: dict = {}

    if not skip_phase1:
        if image_path is None:
            raise ValueError("image_path required when skip_phase1 is false")
        from graphspar3d.pipeline.end_to_end import run_pipeline
        t0 = time.perf_counter()
        mgr = out or OutputManager.create(output_base)
        p1 = run_pipeline(
            image_path, output_base, config_dir, device=device, out=mgr,
            viz_mode=viz_mode, shape_checkpoint=shape_checkpoint,
        )
        stage_times["phase1"] = round(time.perf_counter() - t0, 2)
        out = mgr
    elif out is None:
        raise ValueError("out or image_path required")

    assert out is not None
    qwen_adapter = None
    if use_qwen:
        config.setdefault("llm", {})["load_model"] = True
        try:
            qwen_adapter = load_qwen_adapter(config, models_cfg, force=True)
        except Exception as exc:
            logger.error("Qwen preload failed (Phase 09 will use graph fallback): %s", exc)
            out.write_phase_error("09_qwen", exc, phase_name="09_qwen_qwen_load")

    t0 = time.perf_counter()
    p25 = run_phases2_5(
        scene_graph_path=out.scene_graph_json,
        question=question,
        out=out,
        config=config,
        use_qwen=use_qwen,
        qwen_adapter=qwen_adapter,
    )
    stage_times["phases2_5"] = round(time.perf_counter() - t0, 2)

    try:
        status, paths = validate_all_checkpoints(models_cfg)
        qwen_path = str(models_cfg.get("qwen", {}).get("local_path", "checkpoints/qwen/Qwen2.5-VL-3B"))
        qwen_ok = (PROJECT_ROOT / qwen_path / "config.json").exists()
        status["qwen"] = "OK" if qwen_ok else "MISSING"
        paths["qwen"] = str(PROJECT_ROOT / qwen_path)
        checkpoint_report = {"status": status, "paths": paths}
    except Exception as exc:
        checkpoint_report = {"status": {"error": str(exc)}}

    total = round(time.perf_counter() - t_all, 2)
    out.patch_run_summary({
        "runtime": {
            "total_s": total,
            "stage_times_s": stage_times,
        },
        "meta": {
            "question": question,
            "llm_used": p25.get("llm_used", False),
            "answer": p25.get("final_answer", {}).get("answer"),
            "phases2_5_success": p25.get("success", False),
        },
        "checkpoints": checkpoint_report,
        "phases": p25.get("phases", {}),
        "phase_execution": p25.get("phase_execution", []),
    })

    phases_ok = p25.get("success", False)
    return {
        "run_dir": str(out.run_dir),
        "success": phases_ok,
        "llm_used": p25.get("llm_used", False),
        "answer": p25.get("final_answer", {}).get("answer"),
        "total_runtime_s": total,
        "phases2_5": p25,
        "phase_execution": p25.get("phase_execution", []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full Phase 1–5 pipeline")
    parser.add_argument("--image", default="examples/images/clevr_sample_1.png")
    parser.add_argument("--question", required=True)
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--config_dir", default="configs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run_dir", default=None, help="Skip Phase 1; use existing run")
    parser.add_argument("--skip_phase1", action="store_true")
    parser.add_argument("--no_qwen", action="store_true")
    parser.add_argument("--viz-mode", choices=("minimal", "full"), default=None,
                        help="Override viz.mode from config/default.yaml")
    parser.add_argument("--log_level", default="INFO")
    parser.add_argument(
        "--shape_checkpoint",
        default=None,
        help="CLEVR-trained shape head (default: checkpoints/shape_classifier_best.pth)",
    )
    args = parser.parse_args()
    _setup_logging(args.log_level)

    out = OutputManager.open_run(Path(args.run_dir)) if args.run_dir else None
    result = run_full_pipeline(
        image_path=Path(args.image) if not args.skip_phase1 and not args.run_dir else None,
        question=args.question,
        output_base=PROJECT_ROOT / args.output_dir,
        config_dir=PROJECT_ROOT / args.config_dir,
        device=args.device,
        use_qwen=not args.no_qwen,
        out=out,
        skip_phase1=args.skip_phase1 or bool(args.run_dir),
        viz_mode=args.viz_mode,
        shape_checkpoint=Path(args.shape_checkpoint) if args.shape_checkpoint else None,
    )
    print(json.dumps(result, indent=2))
    phase_ok = result.get("success", False) or result.get("phases2_5", {}).get("success", False)
    sys.exit(0 if phase_ok or args.no_qwen else 1)


if __name__ == "__main__":
    main()
