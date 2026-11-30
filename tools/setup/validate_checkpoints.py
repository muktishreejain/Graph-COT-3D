"""Validate SAM2 + VGGT checkpoints for offline Phase-1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    import yaml
    from graphspar3d.utils.checkpoint_paths import validate_all_checkpoints

    cfg_path = PROJECT_ROOT / "configs" / "models.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}

    status, paths = validate_all_checkpoints(cfg)
    report = {"status": status, "paths": paths}
    out = PROJECT_ROOT / "outputs" / "checkpoint_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
