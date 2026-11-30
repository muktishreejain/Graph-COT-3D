#!/usr/bin/env python3
"""Failure analysis on background-filtered eval + comparison to pre-filter baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.failure_analysis import analyze_eval, write_failure_report_md
from graphspar3d.benchmark.image_runner import answer_questions, enrich_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.report import aggregate_summary, build_result_records
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path


def _grade_eval_to_results(
    eval_dir: Path,
    by_image: Dict[str, List[dict]],
    image_filenames: List[str],
) -> List[dict]:
    all_rows: List[dict] = []
    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            continue
        graph = enrich_graph(json.loads(sg_path.read_text(encoding="utf-8")), probabilistic=False)
        questions = by_image.get(image_fn, [])
        if not questions:
            continue
        preds = answer_questions(graph, questions, log_questions=False)
        for p, q in zip(preds, questions):
            p["ground_truth"] = q.get("answer")
            p["correct"] = answers_match(p.get("prediction", ""), str(q.get("answer", "")))
            p["category"] = q.get("category")
            p["qid"] = q.get("qid")
        all_rows.extend(
            build_result_records(folder.name, str(folder / "image.png"), preds, has_ground_truth=True)
        )
    return all_rows


def _bottleneck_ranking(report: dict) -> List[dict]:
    rows = []
    for cause, v in report.get("root_cause_estimated_gain", {}).items():
        rows.append({
            "root_cause": cause,
            "failures": v.get("failures", 0),
            "pct_of_failures": v.get("pct_of_all_failures", 0),
            "est_gain_if_fixed": v.get("est_accuracy_gain_if_fixed", 0),
        })
    rows.sort(key=lambda r: (-r["failures"], -r["est_gain_if_fixed"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def _load_baseline(baseline_path: Path) -> Optional[dict]:
    if not baseline_path.is_file():
        return None
    return json.loads(baseline_path.read_text(encoding="utf-8"))


def write_comparison_report(
    post: dict,
    baseline: Optional[dict],
    path: Path,
    *,
    post_label: str,
    baseline_label: str,
) -> None:
    ps = post["summary"]
    bs = baseline["summary"] if baseline else {}
    post_bn = _bottleneck_ranking(post)
    base_bn = _bottleneck_ranking(baseline) if baseline else []

    lines = [
        "# Post-Background-Filter Failure Analysis",
        "",
        f"**Filtered eval:** {post_label}",
        f"**Baseline:** {baseline_label}",
        "",
        "## Overall Comparison",
        "",
        "| Metric | Pre-filter | Post-filter | Δ |",
        "|--------|----------:|------------:|--:|",
    ]

    def _row(name: str, key: str, fmt: str = ".2%") -> None:
        b = bs.get(key)
        p = ps.get(key)
        if b is None or p is None:
            return
        delta = p - b
        if fmt == ".2%":
            lines.append(f"| {name} | {b:{fmt}} | {p:{fmt}} | {delta:+.2%} |")
        else:
            lines.append(f"| {name} | {b} | {p} | {p - b:+d} |")

    _row("Overall accuracy", "overall_accuracy")
    _row("GT graph ceiling", "gt_graph_ceiling")
    _row("Predicted graph accuracy", "predicted_graph_accuracy")
    _row("Perception gap", "perception_gap")
    lines.append(f"| Total failures | {bs.get('total_failures', '-')} | {ps.get('total_failures', '-')} | "
                 f"{ps.get('total_failures', 0) - bs.get('total_failures', 0):+d} |")

    lines.extend(["", "## Root-Cause Ranking (Post-Filter)", "",
                  "| Rank | Root Cause | Failures | % Failures | Est. Gain |",
                  "|-----:|------------|--------:|-----------:|----------:|"])
    for r in post_bn:
        lines.append(
            f"| {r['rank']} | {r['root_cause']} | {r['failures']} | {r['pct_of_failures']:.1%} | +{r['est_gain_if_fixed']:.2%} |"
        )

    if baseline:
        lines.extend(["", "## Root-Cause Shift (Pre → Post)", "",
                      "| Root Cause | Pre Failures | Post Failures | Δ |",
                      "|------------|-------------:|--------------:|--:|"])
        pre_counts = baseline.get("root_cause_counts", {})
        post_counts = post.get("root_cause_counts", {})
        all_causes = sorted(set(pre_counts) | set(post_counts), key=lambda c: -post_counts.get(c, 0))
        for cause in all_causes:
            pre_n = pre_counts.get(cause, 0)
            post_n = post_counts.get(cause, 0)
            lines.append(f"| {cause} | {pre_n} | {post_n} | {post_n - pre_n:+d} |")

    lines.extend(["", "## Category Accuracy", "",
                  "| Category | Pre | Post | Δ |",
                  "|----------|----:|-----:|--:|"])
    pre_cat = baseline.get("accuracy_by_category", {}) if baseline else {}
    for cat, v in post.get("accuracy_by_category", {}).items():
        pre_a = pre_cat.get(cat, {}).get("accuracy")
        post_a = v.get("accuracy")
        if pre_a is not None and post_a is not None:
            lines.append(f"| {cat} | {pre_a:.2%} | {post_a:.2%} | {post_a - pre_a:+.2%} |")

    lines.extend(["", "## Spatial Relation Accuracy", "",
                  "| Relation | Pre | Post | Δ |",
                  "|----------|----:|-----:|--:|"])
    pre_rel = baseline.get("accuracy_by_relation", {}) if baseline else {}
    for rel, v in post.get("accuracy_by_relation", {}).items():
        pre_a = pre_rel.get(rel, {}).get("accuracy")
        post_a = v.get("accuracy")
        if pre_a is not None and post_a is not None:
            lines.append(f"| {rel} | {pre_a:.2%} | {post_a:.2%} | {post_a - pre_a:+.2%} |")

    lines.extend(["", "## Attribute Accuracy (on matched nodes in failures)", ""])
    pre_attr = baseline.get("attribute_accuracy_on_matched_failures", {}) if baseline else {}
    post_attr = post.get("attribute_accuracy_on_matched_failures", {})
    lines.append("| Attribute | Pre | Post | Δ |")
    lines.append("|-----------|----:|-----:|--:|")
    for attr in ("shape", "color", "size"):
        pre_a = pre_attr.get(attr)
        post_a = post_attr.get(attr)
        if pre_a is not None and post_a is not None:
            lines.append(f"| {attr} | {pre_a:.2%} | {post_a:.2%} | {post_a - pre_a:+.2%} |")

    lines.extend(["", "## Top 20 Failure Patterns (Post-Filter)", ""])
    for i, item in enumerate(post.get("top_100_failure_patterns", [])[:20], 1):
        lines.append(f"{i}. `{item['pattern']}` — {item['count']} ({item['pct']:.1%})")

    lines.extend(["", "## Updated Bottleneck Ranking", ""])
    if post_bn:
        top = post_bn[0]
        lines.append(
            f"**Dominant remaining error:** `{top['root_cause']}` — "
            f"{top['failures']} failures ({top['pct_of_failures']:.1%} of errors), "
            f"estimated +{top['est_gain_if_fixed']:.2%} if fixed."
        )
    err_rate = 1.0 - ps.get("overall_accuracy", 0)
    lines.append(f"\nRemaining error budget: **{err_rate:.1%}** ({ps.get('total_failures', 0)} failures).")

    if baseline and base_bn and post_bn:
        old_top = base_bn[0]["root_cause"] if base_bn else "?"
        new_top = post_bn[0]["root_cause"] if post_bn else "?"
        lines.append(f"\nBottleneck shifted: **{old_top}** → **{new_top}**")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Post-filter failure analysis + baseline comparison")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument(
        "--eval_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500",
    )
    parser.add_argument(
        "--baseline_failure_json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full" / "failure_analysis" / "failure_analysis.json",
    )
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = args.eval_dir.resolve()
    out_dir = (args.out_dir or eval_dir / "failure_analysis").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    spatial_path = resolve_spatial_questions_path(cfg)
    questions, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    questions_by_qid = {q["qid"]: q for q in questions if q.get("qid")}
    image_filenames = sorted(by_image.keys())

    print(f"Grading {len(image_filenames)} images from {eval_dir} ...")
    all_rows = _grade_eval_to_results(eval_dir, by_image, image_filenames)
    from graphspar3d.benchmark.report import aggregate_summary

    summary = aggregate_summary(all_rows)
    (eval_dir / "clevr_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text(encoding="utf-8"))["scenes"]
    }

    print(f"Running failure analysis on {len(all_rows)} questions ...")
    report = analyze_eval(eval_dir, all_rows, questions_by_qid, scenes_by_index)
    report["bottleneck_ranking"] = _bottleneck_ranking(report)

    (out_dir / "failure_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_failure_report_md(report, out_dir / "failure_analysis_report.md")

    baseline = _load_baseline(args.baseline_failure_json.resolve())
    write_comparison_report(
        report,
        baseline,
        out_dir / "failure_analysis_comparison.md",
        post_label=str(eval_dir),
        baseline_label=str(args.baseline_failure_json.parent.parent),
    )

    if report["failed_questions"]:
        import csv
        fields = [
            "qid", "image_filename", "category", "question", "ground_truth", "prediction",
            "gt_graph_answer", "pred_graph_answer", "root_cause", "root_detail", "program",
        ]
        with (out_dir / "failed_questions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for row in report["failed_questions"]:
                w.writerow({k: row.get(k) for k in fields})

    s = report["summary"]
    print(f"\nPost-filter accuracy: {s['overall_accuracy']:.2%}")
    print(f"Failures: {s['total_failures']}")
    print(f"Top bottleneck: {report['bottleneck_ranking'][0]['root_cause'] if report['bottleneck_ranking'] else '?'}")
    print(f"Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
