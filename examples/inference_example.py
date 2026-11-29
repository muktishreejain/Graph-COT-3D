"""Minimal GraphSpaR3D example: one image + one question -> answer, Graph-CoT, counterfactual evidence.

Run from the repository root (after installation and checkpoint download)::

    python examples/inference_example.py
    python examples/inference_example.py --image examples/images/clevr_sample_2.png \
        --question "Is there an object behind the brown cube?"

The question is parsed by the rule-based parser (no gold program is available for a free-form
question); see docs/evaluation.md for the benchmark (oracle-program) protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graphspar3d.pipeline.end_to_end import run_pipeline  # noqa: E402


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", type=Path, default=ROOT / "examples" / "images" / "clevr_sample_1.png")
    ap.add_argument("--question", default="How many objects are to the left of the blue cylinder?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use_qwen", action="store_true", help="also run the optional Qwen2.5-VL explanation layer")
    ap.add_argument("--output_dir", type=Path, default=ROOT / "outputs" / "examples")
    args = ap.parse_args()

    result = run_pipeline(
        image_path=args.image,
        output_base=args.output_dir,
        config_dir=ROOT / "configs",
        device=args.device,
        log_level="WARNING",
        question=args.question,
        use_qwen=args.use_qwen,
    )
    run_dir = Path(result.get("run_dir", ""))
    graph = _read(run_dir / "05_scene_graph" / "scene_graph.json")
    cot = _read(run_dir / "08_graph_cot" / "graph_cot.json")
    cf = _read(run_dir / "07_counterfactual" / "counterfactual_report.json")
    final = result.get("final_answer") or _read(run_dir / "09_qwen" / "final_answer.json")

    print(f"\nImage    : {args.image}")
    print(f"Question : {args.question}")
    print(f"Graph    : {len(graph.get('nodes', []))} nodes, {len(graph.get('edges', []))} edges")
    print(f"Answer   : {final.get('answer')}")
    print("Graph-CoT:")
    for i, step in enumerate(cot.get("steps", []), 1):
        print(f"  {i}. {step.get('thought') or step}")
    metrics = cf.get("metrics", {})
    if metrics:
        print(f"Counterfactual validation: {json.dumps(metrics)}")
    print(f"\nAll stage outputs: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
