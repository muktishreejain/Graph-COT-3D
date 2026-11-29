"""Aggregate CLEVR results and write summary + markdown report."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

SPATIAL_CATEGORIES = (
    "spatial_single_hop",
    "spatial_count",
    "spatial_list",
    "spatial_multi_hop",
)
OCCLUSION_CATEGORIES = (
    "occlusion_presence",
    "occlusion_query",
    "occlusion_count",
)
COUNTERFACTUAL_CATEGORIES = (
    "counterfactual_visibility",
)


def _question_category(row: dict) -> str:
    return str(row.get("category") or row.get("question_type") or "unknown")


def _format_answer_display(text: Optional[str]) -> str:
    """Preserve list separators for report display (avoid semicolon→space collapse)."""
    if text is None:
        return ""
    s = str(text).strip()
    if ";" in s:
        parts = [p.strip() for p in s.split(";") if p.strip()]
        return "; ".join(parts)
    return s


def build_result_records(
    image_id: str,
    image_path: str,
    predictions: List[dict],
    *,
    has_ground_truth: bool,
) -> List[dict]:
    from graphspar3d.benchmark.answer_matcher import answers_match, normalize_answer

    rows = []
    for p in predictions:
        gt = p.get("ground_truth")
        if gt is None and "answer" in p:
            gt = p.get("answer")
        pred = p.get("prediction", "")
        correct: Optional[bool] = None
        if has_ground_truth and gt is not None:
            correct = answers_match(pred, str(gt))
        rows.append({
            "image_id": image_id,
            "image_path": image_path,
            "qid": p.get("qid"),
            "question_index": p.get("question_index"),
            "question": p.get("question"),
            "question_type": p.get("question_type", p.get("category", "attribute")),
            "category": p.get("category"),
            "ground_truth": normalize_answer(str(gt)) if gt is not None else None,
            "ground_truth_display": _format_answer_display(str(gt)) if gt is not None else None,
            "prediction": pred,
            "correct": correct,
            "confidence": p.get("confidence"),
            "compiled_program": p.get("compiled_program"),
        })
    return rows


def _accuracy_for(rows: List[dict]) -> Optional[float]:
    graded = [r for r in rows if r.get("correct") is not None]
    if not graded:
        return None
    correct = sum(1 for r in graded if r["correct"])
    return round(correct / len(graded), 4)


def aggregate_summary(all_rows: List[dict]) -> dict:
    graded = [r for r in all_rows if r.get("correct") is not None]
    correct = sum(1 for r in graded if r["correct"])
    by_type: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in graded:
        t = _question_category(r)
        by_type[t]["total"] += 1
        if r["correct"]:
            by_type[t]["correct"] += 1

    accuracy_by_type = {
        t: round(v["correct"] / max(v["total"], 1), 4)
        for t, v in sorted(by_type.items())
    }

    spatial_rows = [r for r in graded if _question_category(r) in SPATIAL_CATEGORIES]
    occlusion_rows = [r for r in graded if _question_category(r) in OCCLUSION_CATEGORIES]
    counterfactual_rows = [r for r in graded if _question_category(r) in COUNTERFACTUAL_CATEGORIES]
    spatial_correct = sum(1 for r in spatial_rows if r["correct"])
    occlusion_correct = sum(1 for r in occlusion_rows if r["correct"])
    counterfactual_correct = sum(1 for r in counterfactual_rows if r["correct"])

    images = {r["image_id"] for r in all_rows}
    return {
        "num_images": len(images),
        "num_questions": len(all_rows),
        "num_graded": len(graded),
        "correct": correct,
        "accuracy": round(correct / max(len(graded), 1), 4) if graded else None,
        "spatial_num_graded": len(spatial_rows),
        "spatial_correct": spatial_correct,
        "spatial_accuracy": (
            round(spatial_correct / len(spatial_rows), 4) if spatial_rows else None
        ),
        "occlusion_num_graded": len(occlusion_rows),
        "occlusion_correct": occlusion_correct,
        "occlusion_accuracy": (
            round(occlusion_correct / len(occlusion_rows), 4) if occlusion_rows else None
        ),
        "counterfactual_num_graded": len(counterfactual_rows),
        "counterfactual_correct": counterfactual_correct,
        "counterfactual_accuracy": (
            round(counterfactual_correct / len(counterfactual_rows), 4)
            if counterfactual_rows else None
        ),
        "accuracy_by_type": accuracy_by_type,
        "has_ground_truth": bool(graded),
    }


def failure_cases(all_rows: List[dict], limit: int = 50) -> List[dict]:
    fails = [r for r in all_rows if r.get("correct") is False]
    return fails[:limit]


def top_failure_categories(fails: List[dict], top_k: int = 5) -> List[dict]:
    ctr = Counter(_question_category(r) for r in fails)
    return [{"category": k, "count": v} for k, v in ctr.most_common(top_k)]


def write_final_report_md(path: Path, summary: dict, all_rows: List[dict], fails: List[dict]) -> None:
    lines = [
        "# CLEVR Evaluation Report",
        "",
        "## Dataset Statistics",
        "",
        f"- Images evaluated: **{summary['num_images']}**",
        f"- Questions total: **{summary['num_questions']}**",
        f"- Questions graded: **{summary.get('num_graded', 0)}**",
        f"- Ground truth available: **{summary.get('has_ground_truth')}**",
        "",
        "## Overall Accuracy (spatial categories only)",
        "",
    ]
    if summary.get("spatial_accuracy") is not None:
        lines.append(
            f"**{summary['spatial_accuracy'] * 100:.2f}%** "
            f"({summary['spatial_correct']}/{summary['spatial_num_graded']})"
        )
    else:
        lines.append("_No spatial questions graded._")
    lines.extend([
        "",
        "## All Questions (includes occlusion — experimental)",
        "",
    ])
    if summary.get("accuracy") is not None:
        lines.append(
            f"**{summary['accuracy'] * 100:.2f}%** ({summary['correct']}/{summary['num_graded']})"
        )
    lines.extend(["", "## Accuracy By Question Type", ""])
    for t, acc in summary.get("accuracy_by_type", {}).items():
        tag = ""
        if t in OCCLUSION_CATEGORIES:
            tag = " _(experimental/unsupported)_"
        lines.append(f"- **{t}**: {acc * 100:.2f}%{tag}")
    if summary.get("occlusion_num_graded"):
        lines.extend([
            "",
            "## Occlusion (experimental / unsupported)",
            "",
            f"Accuracy: **{(summary.get('occlusion_accuracy') or 0) * 100:.2f}%** "
            f"({summary['occlusion_correct']}/{summary['occlusion_num_graded']})",
        ])
    lines.extend(["", "## Spatial Reasoning Breakdown", ""])
    spatial_sections = [
        ("spatial_single_hop", "Spatial Single-Hop"),
        ("spatial_count", "Spatial Count"),
        ("spatial_list", "Spatial List"),
        ("spatial_multi_hop", "Spatial Multi-Hop"),
    ]
    by_type = summary.get("accuracy_by_type", {})
    for type_key, section in spatial_sections:
        acc = by_type.get(type_key)
        lines.append(f"### {section}")
        lines.append("")
        if acc is not None:
            lines.append(f"Accuracy: **{acc * 100:.2f}%**")
        else:
            lines.append("_No graded questions in this category._")
        lines.append("")
    lines.extend(["## Failure Cases", ""])
    if not fails:
        lines.append("_No failures (or no ground truth)._")
    else:
        for f in fails:
            gt_disp = f.get("ground_truth_display") or f.get("ground_truth")
            lines.extend([
                f"- **Image**: `{f.get('image_path')}`",
                f"  - Question: {f.get('question')}",
                f"  - Ground truth: `{gt_disp}`",
                f"  - Prediction: `{f.get('prediction')}`",
                "",
            ])
    path.write_text("\n".join(lines), encoding="utf-8")


def save_outputs(
    output_dir: Path,
    all_rows: List[dict],
    summary: dict,
    *,
    dataset: Optional[str] = None,
    split: Optional[str] = None,
    ablation_tag: Optional[str] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_summary = dict(summary)
    if dataset is not None:
        out_summary["dataset"] = dataset
    if split is not None:
        out_summary["split"] = split
    if ablation_tag is not None:
        out_summary["ablation_tag"] = ablation_tag
    with open(output_dir / "clevr_results.json", "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    fails = failure_cases(all_rows)
    write_final_report_md(output_dir / "final_report.md", out_summary, all_rows, fails)
