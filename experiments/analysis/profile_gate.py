#!/usr/bin/env python3
"""Profile gate_perception and write debug artifacts."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DEBUG_DIR = PROJECT_ROOT / "outputs" / "debug"


def _write_callgraph() -> None:
    text = """# CLEVR Gate Perception — Runtime Call Graph

Generated from static analysis of `experiments/analysis/gate_perception.py` (optimized path).

## Optimized gate path (default)

```
experiments/analysis/gate_perception.py::main()
  └─ clevr.image_runner.run_perception_pipeline()
       └─ main.run_pipeline(run_phases_06_09=False, use_qwen=False, skip_visualizations=True)
            ├─ pipeline.stage01_masks.Stage01Masks.run()
            │    └─ models.sam2_amg.SAM2AutomaticMaskGenerator
            │         ├─ load_model()          [SAM2 weights → GPU]
            │         ├─ discover()            [automatic mask generation]
            │         ├─ save_outputs()        [masks.json, mask PNGs]
            │         └─ unload_model()
            ├─ pipeline.stage03_vggt.Stage03VGGT.run()   [if vggt_before_attributes=true]
            │    └─ models.vggt_adapter.VGGTAdapter
            │         ├─ load_model()          [VGGT-1B → GPU, fp32]
            │         ├─ run_inference()
            │         ├─ save_outputs()        [point_map.npz]
            │         └─ unload_model()        [before visualization]
            ├─ stage01.refine_with_pointmap()  [depth split; reuses masks, no SAM2 reload]
            ├─ pipeline.stage02_attributes.Stage02Attributes.run()
            │    └─ models.attribute_classifier.Dinov2AttributeClassifier
            │         ├─ Dinov2ShapeClassifier.load_model()
            │         ├─ Dinov2ColorClassifier.load_model(shared encoder)
            │         ├─ Dinov2MaterialClassifier.load_model(shared encoder)
            │         ├─ predict_batch()
            │         └─ unload_model()
            ├─ pipeline.stage04_mask_projection.Stage04MaskProjection.run()
            ├─ perception.apply.apply_perception_refinement()  [size/shape from geometry]
            ├─ utils.object_registry.build_object_registry()
            ├─ perception.dedup.deduplicate_objects()
            └─ pipeline.stage05_scene_graph.Stage05SceneGraph.run()
                 └─ graph.scene_graph_builder.SceneGraphBuilder
                      ├─ build graph (nodes + spatial/occlusion edges)
                      └─ save_json(scene_graph.json)   [PNG skipped when skip_visualizations]
  └─ reasoning.spatial_program.execute_spatial_program()  [anchor count checks]
  └─ clevr.image_runner.copy_gate_artifacts()  [minimal copy]
  └─ clevr.image_runner.save_image_artifacts()
```

## Legacy gate path (--legacy-full-path)

Same as above, plus:

```
  └─ clevr.image_runner.run_extended_phases()
       └─ scripts.run_phases2_5.run_phases2_5()
            ├─ Phase 06: reasoning trace
            ├─ Phase 07: counterfactual
            ├─ Phase 08: graph-CoT
            └─ Phase 09: Qwen LLM (if enabled)
  └─ clevr.image_runner.copy_phase_artifacts()  [full 01-08 tree]
  └─ SceneGraph3DVisualizer + SAM2 overlay + VGGT vis + stage05 PNG  [when skip_visualizations=False]
```

## What gate_perception does NOT launch

| Entry point | Launched by gate? |
|-------------|-------------------|
| `run_full_pipeline.py` | No |
| `tools/eval/evaluate_clevr_questions.py` | No |
| `tools/run/run_clevr_val_full.py` | No |
| `ProcessPoolExecutor` workers | No (only in full eval with `--workers > 1`) |
| Subprocess of `main.py` | No (direct import) |

## Single-process guarantee

`gate_perception.py` runs in **one Python process**. Multiple `python.exe` instances during a gate run usually come from **other** jobs (full eval, conda, IDE) — not from the gate itself.

## Model load order (single run)

1. SAM2 — load → infer → unload
2. VGGT — load → infer → unload (once; early path when `vggt_before_attributes: true`)
3. DINOv2 + shape/color/material heads — load → infer → unload (shared encoder)
"""
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    (DEBUG_DIR / "runtime_callgraph.md").write_text(text, encoding="utf-8")


def _capture_process_tree(out_path: Path) -> None:
    lines = [f"Captured at {time.strftime('%Y-%m-%d %H:%M:%S')}", f"PID={os.getpid()}", ""]
    try:
        r = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
                "Select-Object ProcessId,ParentProcessId,CommandLine | Format-List",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines.append(r.stdout or r.stderr or "(no output)")
    except Exception as exc:
        lines.append(f"process tree capture failed: {exc}")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-index", type=int, default=14482)
    parser.add_argument("--legacy", action="store_true", help="Also run legacy full path (slow).")
    args = parser.parse_args()

    _write_callgraph()
    _capture_process_tree(DEBUG_DIR / "process_tree_before.txt")

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "experiments" / "analysis" / "gate_perception.py"),
        "--device", args.device,
        "--image-index", str(args.image_index),
        "--profile",
    ]
    print("Running optimized gate with profiling ...")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"Optimized gate finished in {elapsed}s (exit={proc.returncode})")

    _capture_process_tree(DEBUG_DIR / "process_tree_after.txt")

    if args.legacy:
        print("Running legacy gate (--legacy-full-path) ...")
        legacy_cmd = cmd + ["--legacy-full-path"]
        t1 = time.perf_counter()
        subprocess.run(legacy_cmd, cwd=str(PROJECT_ROOT))
        legacy_elapsed = round(time.perf_counter() - t1, 1)
        print(f"Legacy gate finished in {legacy_elapsed}s")

    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
