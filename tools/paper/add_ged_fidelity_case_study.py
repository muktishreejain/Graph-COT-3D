#!/usr/bin/env python
"""Add a "Why GED and Fidelity Diverge" case-study paragraph to
results_section.tex, backed by concrete images from the evaluation set.

Recomputes everything from the original scene graph / predictions.json
files (nothing hardcoded except which two images and anchor objects to
analyze) so the numbers stay traceable and reproducible. Safe to re-run:
the inserted block is bounded by sentinel comments and replaced in place
rather than duplicated.

Default cases are the two verified in conversation:
  - image_000172 (anchor: purple cylinder) -- high GED, perfect fidelity
  - "image_000101 F" (anchor: yellow sphere) -- low GED, collapsed fidelity

Example
-------
    python tools/paper/add_ged_fidelity_case_study.py --root outputs/clevr_spatialocc_10k/full
"""

from __future__ import annotations

import argparse
from pathlib import Path

from graphspar3d.sg_quality_eval.aggregate import fidelity_dataframe, ged_dataframe
from graphspar3d.sg_quality_eval.consistency_eval import compute_consistency
from graphspar3d.sg_quality_eval.executability_eval import compute_fidelity
from graphspar3d.sg_quality_eval.ged_eval import compute_ged_for_pairs
from graphspar3d.sg_quality_eval.io_utils import discover_pairs_from_root, load_json
from graphspar3d.sg_quality_eval.qualitative import analyze_anchor_divergence
from graphspar3d.sg_quality_eval.report import generate_ged_fidelity_divergence_note

_START = "% === BEGIN AUTO-GENERATED: GED/FIDELITY DIVERGENCE CASE STUDY ==="
_END = "% === END AUTO-GENERATED: GED/FIDELITY DIVERGENCE CASE STUDY ==="

_DEFAULT_CASES = [
    ("image_000172", "purple", "cylinder"),
    ("image_000101 F", "yellow", "sphere"),
]


def build_case(pairs_by_id, image_id: str, anchor_color: str, anchor_shape: str) -> dict:
    p = pairs_by_id[image_id]
    pred_graph = load_json(p.pred_path)
    gt_graph = load_json(p.gt_path)
    preds_json = load_json(p.predictions_path) if p.predictions_path else None

    div = analyze_anchor_divergence(pred_graph, gt_graph, anchor_color, anchor_shape)
    if div is None or not div["anchor_matched"]:
        raise SystemExit(f"Anchor '{anchor_color} {anchor_shape}' not resolvable in {image_id}.")

    consistency = compute_consistency(image_id, pred_graph).consistency_score
    fidelity = compute_fidelity(image_id, pred_graph, gt_graph, consistency, preds_json)
    ged_result = compute_ged_for_pairs([p], workers=1)[0]

    return {
        "image_id": image_id,
        "ged": ged_result.ged,
        "fidelity_pct": 100.0 * fidelity.fidelity,
        "num_questions": fidelity.num_questions,
        **div,
    }


def dataset_wide_correlation(pairs) -> float:
    pred_graphs = {p.image_id: load_json(p.pred_path) for p in pairs}
    gt_graphs = {p.image_id: load_json(p.gt_path) for p in pairs}
    ged_df = ged_dataframe(compute_ged_for_pairs(pairs, workers=1))
    fidelity_results = []
    for p in pairs:
        cons = compute_consistency(p.image_id, pred_graphs[p.image_id]).consistency_score
        preds_json = load_json(p.predictions_path) if p.predictions_path else None
        fidelity_results.append(
            compute_fidelity(p.image_id, pred_graphs[p.image_id], gt_graphs[p.image_id], cons, preds_json)
        )
    fidelity_df = fidelity_dataframe(fidelity_results)
    merged = fidelity_df.merge(ged_df, on="image_id", how="inner")
    return float(merged["fidelity"].corr(merged["ged"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--results-section", type=Path, default=Path("results/metrics/results_section.tex")
    )
    args = parser.parse_args()

    pairs = discover_pairs_from_root(args.root)
    if not pairs:
        raise SystemExit(f"No matched pairs found under {args.root}")
    pairs_by_id = {p.image_id: p for p in pairs}

    missing = [img for img, _, _ in _DEFAULT_CASES if img not in pairs_by_id]
    if missing:
        raise SystemExit(f"Case-study image(s) not found under {args.root}: {missing}")

    print("[case-study] Computing dataset-wide fidelity/GED correlation ...")
    correlation = dataset_wide_correlation(pairs)

    print("[case-study] Analyzing anchor-relative divergence for each case ...")
    cases = [build_case(pairs_by_id, img, color, shape) for img, color, shape in _DEFAULT_CASES]
    for c in cases:
        print(f"  {c['image_id']}: GED={c['ged']:.0f} fidelity={c['fidelity_pct']:.0f}% "
              f"anchor={c['anchor']} anchor_mismatch={c['anchor_mismatched_pairs']}/{c['total_mismatched_pairs']}")

    paragraph = generate_ged_fidelity_divergence_note(cases, correlation)
    block = f"{_START}\n{paragraph}\n{_END}"

    if not args.results_section.exists():
        raise SystemExit(f"{args.results_section} does not exist -- run the main pipeline first.")
    text = args.results_section.read_text(encoding="utf-8")

    if _START in text and _END in text:
        pre = text.split(_START)[0]
        post = text.split(_END)[1]
        new_text = pre + block + post
    else:
        marker = "\\textbf{Graph Statistics.}"
        if marker in text:
            new_text = text.replace(marker, block + "\n\n" + marker, 1)
        else:
            new_text = text.rstrip("\n") + "\n\n" + block + "\n"

    args.results_section.write_text(new_text, encoding="utf-8")
    print(f"[case-study] Updated {args.results_section}")


if __name__ == "__main__":
    main()
