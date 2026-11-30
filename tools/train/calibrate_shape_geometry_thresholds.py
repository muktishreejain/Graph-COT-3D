"""Calibrate extent shape thresholds from CLEVR GT nominal geometry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.perception.shape_thresholds import (
    calibrate_from_clevr_nominal,
    calibration_report,
    save_shape_thresholds,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=400, help="Rotations per shape class")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "configs" / "shape_geometry_thresholds.json")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "outputs" / "debug_shapes" / "calibration.json")
    args = parser.parse_args()

    thresholds, per_shape = calibrate_from_clevr_nominal(samples_per_class=args.samples)
    out_path = save_shape_thresholds(thresholds, args.out)

    report_md = calibration_report(thresholds, per_shape)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "thresholds": thresholds.to_dict(),
        "per_shape_z_xy": {k: {"n": len(v), "p10": float(__import__("numpy").percentile(v, 10)) if v else 0,
                               "p50": float(__import__("numpy").median(v)) if v else 0,
                               "p90": float(__import__("numpy").percentile(v, 90)) if v else 0}
                          for k, v in per_shape.items()},
        "report_md": report_md,
    }
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(report_md)


if __name__ == "__main__":
    main()
