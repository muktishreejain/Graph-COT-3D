#!/usr/bin/env python3
"""Replay mask-processing ablation stages and write per-configuration metrics."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.eval_paths import resolve_config_dir, resolve_eval_output_dir
from graphspar3d.benchmark.mask_ablation import ABLATION_ROWS, repair_node_recall, run_ablation_eval

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mask-processing ablation replay on saved eval artifacts")
    parser.add_argument("--eval-dir", type=Path, required=True, help="Primary full-pipeline eval directory")
    parser.add_argument("--output-base", type=Path, default=PROJECT_ROOT / "outputs" / "paper" / "ablation")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--limit", type=int, default=0, help="Limit images for replay rows (0 = all)")
    parser.add_argument("--rows", nargs="*", default=None, help="Optional slugs to run (default: all)")
    parser.add_argument("--skip-if-complete", action="store_true",
                        help="Skip replay when summary.json already exists")
    parser.add_argument("--repair-node-recall", action="store_true",
                        help="Only recompute node_recall_report.json from scene_graphs/")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("graph").setLevel(logging.WARNING)
    logging.getLogger("pipeline").setLevel(logging.WARNING)

    cfg = load_clevr_config(args.config)
    eval_dir = args.eval_dir.resolve()
    manifest_path = eval_dir / "run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset = args.dataset or manifest.get("dataset", "clevr")
        split = args.split or manifest.get("split", "val")
    else:
        dataset = args.dataset or "clevr"
        split = args.split or "val"

    config_dir = resolve_config_dir(cfg)
    rows = [r for r in ABLATION_ROWS if not args.rows or r["slug"] in args.rows]
    results = []
    for row in rows:
        out_dir = args.output_base / row["slug"]
        if args.repair_node_recall:
            logger.info("Repairing node recall: %s", row["configuration"])
            report = repair_node_recall(eval_dir, out_dir, dataset, split, cfg)
            results.append({
                "configuration": row["configuration"],
                "duplicate_rate": report.get("aggregate", {}).get("duplicate_rate"),
                "object_recall": report.get("aggregate", {}).get("object_recall"),
                "num_images": report.get("num_images", 0),
                "status": "ok" if report.get("num_images", 0) > 0 else "unavailable",
            })
            continue
        logger.info("Running ablation: %s -> %s", row["configuration"], out_dir)
        result = run_ablation_eval(
            eval_dir,
            out_dir,
            dataset,
            split,
            cfg,
            row,
            limit=args.limit,
            config_dir=config_dir,
            skip_if_complete=args.skip_if_complete,
        )
        results.append(result)
        logger.info(
            "  duplicate_rate=%s object_recall=%s qa_accuracy=%s status=%s",
            result.get("duplicate_rate"),
            result.get("object_recall"),
            result.get("qa_accuracy"),
            result.get("status"),
        )

    summary_path = args.output_base / "ablation_summary.json"
    args.output_base.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
