"""
run_calibration.py — Confidence calibration (ECE + reliability diagrams).

Uses CLEVR GT when available, otherwise reports diagnostic status from run outputs.

Usage:
    python scripts/run_calibration.py --run_dir outputs/run_xxx
    python scripts/run_calibration.py --run_dir outputs/run_xxx --clevr_scenes data/CLEVR_v1.0/scenes/CLEVR_val_scenes.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--clevr_scenes", default="data/CLEVR_v1.0/scenes/CLEVR_val_scenes.json")
    p.add_argument("--scene_index", type=int, default=0)
    args = p.parse_args()

    from scripts.evaluate_clevr_pipeline import run_evaluation

    clevr = Path(args.clevr_scenes)
    result = run_evaluation(
        Path(args.run_dir),
        clevr_scenes=clevr if clevr.exists() else None,
        scene_index=args.scene_index,
    )

    cal_dir = PROJECT_ROOT / "outputs" / "evaluation" / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)

    if not result.get("gt_available"):
        for name in ("shape", "material", "relation", "color", "size"):
            report = {
                "name": name,
                "ece": None,
                "n_samples": 0,
                "note": "Ground truth unavailable — provide CLEVR_val_scenes.json for calibration",
            }
            with open(cal_dir / f"{name}_ece.json", "w") as f:
                json.dump(report, f, indent=2)

    print(json.dumps({"calibration_dir": str(cal_dir), **result}, indent=2))


if __name__ == "__main__":
    main()
