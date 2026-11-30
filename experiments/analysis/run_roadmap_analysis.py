#!/usr/bin/env python3
"""Run full post-filter roadmap analysis (phases 1-5)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.roadmap_analysis import run_full_roadmap_analysis
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path


def _write_roadmap_md(report: dict, path: Path) -> None:
    cf = report.get("phase5_counterfactual_roadmap", {})
    bn = report.get("updated_bottleneck_ranking", [])
    p1 = report.get("phase1_phantom_analysis", {})
    p2 = report.get("phase2_under_detection", {})
    p3 = report.get("phase3_attribute_analysis", {})
    p4 = report.get("phase4_scene_graph_construction", {})
    shape = p3.get("shape_confusion_matched", {})

    lines = [
        "# Accuracy Roadmap (Post Background Filter)",
        "",
        f"**Current accuracy:** {report.get('current_accuracy', 0):.2%}",
        f"**GT ceiling:** 100.00%",
        "",
        "## Updated Bottleneck Ranking",
        "",
        "| Rank | Root Cause | Failures | Est. Gain |",
        "|-----:|------------|--------:|----------:|",
    ]
    for r in bn:
        lines.append(
            f"| {r['rank']} | {r['root_cause']} | {r.get('failures', 0)} | "
            f"+{r.get('est_accuracy_gain_if_fixed', 0):.2%} |"
        )

    lines.extend([
        "",
        "## Phase 1 — Phantom Analysis",
        "",
        f"- Total full-object phantoms: **{p1.get('total_phantoms', 0)}**",
        f"- Harmful only: **{p1.get('harmful_only', 0)}**",
        f"- Useful only: **{p1.get('useful_only', 0)}**",
        f"- Mixed: **{p1.get('mixed', 0)}**",
        f"- Questions fixed if remove harmful-only: **{p1.get('total_questions_fixed_if_remove_harmful_only', 0)}**",
        f"- Creation stage: **SAM proposal generation** (`models/sam2_amg.py`)",
        "",
        "## Phase 2 — Under-Detection",
        "",
        f"- Missed GT objects: **{p2.get('total_missed_gt_objects', 0)}**",
        f"- Likely causes: `{p2.get('likely_cause_counts', {})}`",
        f"- Size histogram: `{p2.get('histograms', {}).get('size', {})}`",
        "",
        "## Phase 3 — Attributes",
        "",
        f"- Attribute failures: **{p3.get('total_failures', 0)}**",
        f"- Perfect shape fixes: **{p3.get('counterfactual', {}).get('perfect_shape_matched', {}).get('fixed', 0)}**",
        f"- Perfect color fixes: **{p3.get('counterfactual', {}).get('perfect_color_matched_only', {}).get('fixed', 0)}**",
        f"- Shape accuracy (matched): **{shape.get('shape_accuracy', 0):.2%}**",
        "",
        "### Top Shape Confusions",
        "",
    ])
    for item in shape.get("top_confusions", [])[:10]:
        lines.append(f"- {item['gt']} → {item['pred']}: {item['count']}")

    lines.extend([
        "",
        "## Phase 4 — Scene Graph Construction",
        "",
        f"- Failures: **{p4.get('total_failures', 0)}**",
        f"- Subtypes: `{p4.get('subtype_counts', {})}`",
        f"- Code: `pipeline/stage05_scene_graph.py`, `graph/scene_graph_builder.py`",
        "",
        "## Phase 5 — Counterfactual ROI",
        "",
        "| Fix | Gain (pp) | Status |",
        "|-----|----------:|--------|",
    ])
    for f in cf.get("fixes", []):
        gain = f.get("oracle_gain_pp", f.get("measured_gain_pp", 0))
        lines.append(f"| {f['fix']} | {gain:+.2f} | {f.get('status')} |")

    lines.extend([
        "",
        "## Projected Milestones",
        "",
    ])
    for k, v in cf.get("milestones", {}).items():
        lines.append(f"- **{k}**: {v}%")

    lines.extend([
        "",
        "## Code Files Responsible",
        "",
    ])
    for area, files in report.get("code_files_responsible", {}).items():
        lines.append(f"- **{area}**: {', '.join(f'`{f}`' for f in files)}")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500")
    parser.add_argument("--failure_json", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    eval_dir = args.eval_dir.resolve()
    fail_path = args.failure_json or eval_dir / "failure_analysis" / "failure_analysis.json"
    out_dir = (args.out_dir or eval_dir / "roadmap_analysis").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    failure_report = json.loads(fail_path.read_text(encoding="utf-8"))
    cfg = load_clevr_config(PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    spatial_path = resolve_spatial_questions_path(cfg)
    questions, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    questions_by_qid = {q["qid"]: q for q in questions if q.get("qid")}
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text(encoding="utf-8"))["scenes"]
    }

    print("Running roadmap analysis (phases 1-5) ...")
    report = run_full_roadmap_analysis(
        eval_dir, failure_report, scenes_by_index, by_image, questions_by_qid,
        sorted(by_image.keys()),
    )

    out_json = out_dir / "roadmap_analysis.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_roadmap_md(report, out_dir / "roadmap_analysis.md")
    print(f"Report: {out_json}")
    print(f"Milestones: {report['phase5_counterfactual_roadmap'].get('milestones')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
