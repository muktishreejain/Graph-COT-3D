"""Orchestrates the full scene graph quality evaluation and writes all
figures/tables/metrics/results-text outputs. Reads already-generated
predicted and ground-truth scene graph JSON files only -- no model
training or inference happens here.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from . import aggregate, figures, report, tables
from .consistency_eval import compute_consistency
from .executability_eval import compute_executability, compute_fidelity
from .ged_eval import compute_ged_for_pairs
from .graph_stats_eval import compute_graph_stats
from .io_utils import (
    ScenePair,
    discover_pairs_from_flat_dirs,
    discover_pairs_from_root,
    load_json,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Scene graph quality evaluation for GraphSpaR-3D "
        "(GED, consistency, symbolic executability/fidelity, graph statistics). "
        "Operates only on existing predicted/ground-truth scene graph JSON files."
    )
    src = p.add_argument_group("input layout (choose one)")
    src.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Directory with per-image sub-directories, each containing "
        "scene_graph.json (prediction) and gt_scene_graph.json (ground truth), "
        "optionally predictions.json for measured fidelity. "
        "e.g. outputs/clevr_spatialocc_10k/full",
    )
    src.add_argument("--pred-dir", type=Path, default=None, help="Flat directory of predicted graph JSON files.")
    src.add_argument("--gt-dir", type=Path, default=None, help="Flat directory of ground-truth graph JSON files.")

    p.add_argument("--output-dir", type=Path, default=Path("results"), help="Root output directory (default: results/).")
    p.add_argument("--sample", type=int, default=None, help="Randomly subsample to N image pairs (default: use all).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for --sample.")
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes for GED computation (default: 1).")
    p.add_argument("--top-n", type=int, default=10, help="Size of best/worst GED tables (default: 10).")
    return p


def _select_pairs(args: argparse.Namespace) -> list[ScenePair]:
    if args.root is not None:
        pairs = discover_pairs_from_root(args.root)
    elif args.pred_dir is not None and args.gt_dir is not None:
        pairs = discover_pairs_from_flat_dirs(args.pred_dir, args.gt_dir)
    else:
        raise SystemExit("Provide either --root, or both --pred-dir and --gt-dir.")

    if not pairs:
        raise SystemExit("No matched (prediction, ground-truth) scene graph pairs were found.")

    if args.sample is not None and args.sample < len(pairs):
        rng = random.Random(args.seed)
        pairs = rng.sample(pairs, args.sample)
        pairs.sort(key=lambda p: p.image_id)
    return pairs


def run(args: argparse.Namespace) -> None:
    pairs = _select_pairs(args)
    n = len(pairs)
    print(f"[sg_quality_eval] Evaluating {n} predicted/ground-truth scene graph pairs.")

    fig_dir = args.output_dir / "figures"
    tab_dir = args.output_dir / "tables"
    met_dir = args.output_dir / "metrics"
    for d in (fig_dir, tab_dir, met_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading scene graphs ...")
    pred_graphs = {p.image_id: load_json(p.pred_path) for p in pairs}
    gt_graphs = {p.image_id: load_json(p.gt_path) for p in pairs}

    # ---------------------------------------------------------------- GED
    print("[2/5] Computing Graph Edit Distance ...")
    ged_results = compute_ged_for_pairs(pairs, workers=args.workers)
    ged_df = aggregate.ged_dataframe(ged_results)
    ged_stats = aggregate.ged_stats_summary(ged_df)

    tables.save_table(aggregate.ged_summary_table(ged_df), "ged_per_image", tab_dir,
                       caption="Graph Edit Distance per image.", label="tab:ged_per_image")
    tables.save_table(ged_df, "ged_per_image_full", tab_dir,
                       caption="Graph Edit Distance per image (full detail).", label="tab:ged_full")
    tables.save_table(aggregate.ged_top_n(ged_df, args.top_n, best=True), "ged_top10_best", tab_dir,
                       caption=f"Top-{args.top_n} best (lowest GED) predicted scene graphs.", label="tab:ged_best")
    tables.save_table(aggregate.ged_top_n(ged_df, args.top_n, best=False), "ged_top10_worst", tab_dir,
                       caption=f"Top-{args.top_n} worst (highest GED) predicted scene graphs.", label="tab:ged_worst")
    figures.plot_ged_histogram(ged_df, fig_dir / "ged_histogram.png")
    (met_dir / "ged_summary.json").write_text(json.dumps(ged_stats, indent=2), encoding="utf-8")

    # --------------------------------------------------------- Consistency
    print("[3/5] Computing Scene Graph Consistency Scores ...")
    consistency_results = [compute_consistency(p.image_id, pred_graphs[p.image_id]) for p in pairs]
    consistency_df = aggregate.consistency_dataframe(consistency_results)
    consistency_stats = aggregate.consistency_stats_summary(consistency_df)

    tables.save_table(aggregate.consistency_summary_table(consistency_df), "consistency_per_image", tab_dir,
                       caption="Scene Graph Consistency Score per image.", label="tab:consistency")
    figures.plot_consistency(consistency_df, fig_dir / "consistency_scores.png")
    (met_dir / "consistency_summary.json").write_text(json.dumps(consistency_stats, indent=2), encoding="utf-8")

    # ---------------------------------------------- Executability/Fidelity
    print("[4/5] Computing Symbolic Executability and Graph Fidelity ...")
    exec_results = [compute_executability(p.image_id, pred_graphs[p.image_id]) for p in pairs]
    exec_df = aggregate.executability_dataframe(exec_results)
    reason_table = aggregate.executability_reason_table(exec_df)
    exec_pct = 100.0 * exec_df["executable"].mean()
    reason_pct = dict(zip(reason_table["Reason"], reason_table["Percentage"]))

    consistency_by_image = dict(zip(consistency_df["image_id"], consistency_df["consistency_score"]))
    fidelity_results = []
    n_measured = 0
    for p in pairs:
        preds_json = load_json(p.predictions_path) if p.predictions_path else None
        if preds_json is not None:
            n_measured += 1
        fidelity_results.append(
            compute_fidelity(
                p.image_id,
                pred_graphs[p.image_id],
                gt_graphs[p.image_id],
                consistency_by_image[p.image_id],
                preds_json,
            )
        )
    fidelity_df = aggregate.fidelity_dataframe(fidelity_results)
    fidelity_mean = float(fidelity_df["fidelity"].mean())
    fidelity_method = "measured" if n_measured == n else ("mixed" if n_measured > 0 else "estimated")

    tables.save_table(reason_table, "executability_reasons", tab_dir,
                       caption="Symbolic executability failure breakdown.", label="tab:executability")
    tables.save_table(fidelity_df.rename(columns={
        "image_id": "Image", "fidelity": "Fidelity", "method": "Method",
        "num_questions": "Num Questions", "num_correct": "Num Correct"}),
        "fidelity_per_image", tab_dir,
        caption="Graph fidelity per image.", label="tab:fidelity")
    figures.plot_executability_pie(reason_table, fig_dir / "executability_pie.png")
    (met_dir / "executability_summary.json").write_text(
        json.dumps({
            "graph_executability_pct": exec_pct,
            "reason_breakdown_pct": reason_pct,
            "graph_fidelity_mean": fidelity_mean,
            "fidelity_method": fidelity_method,
            "n_images_with_measured_fidelity": n_measured,
        }, indent=2), encoding="utf-8")

    # --------------------------------------------------------- Graph stats
    print("[5/5] Computing graph statistics ...")
    stats_results = []
    for p in pairs:
        stats_results.append(compute_graph_stats(p.image_id, pred_graphs[p.image_id], "pred"))
        stats_results.append(compute_graph_stats(p.image_id, gt_graphs[p.image_id], "gt"))
    stats_df = aggregate.graph_stats_dataframe(stats_results)
    stats_summary_df = aggregate.graph_stats_summary_table(stats_df)

    tables.save_table(stats_df, "graph_stats_per_image", tab_dir,
                       caption="Per-image graph statistics (predicted and ground truth).", label="tab:graph_stats_full")
    tables.save_table(stats_summary_df, "graph_stats_summary", tab_dir,
                       caption="Summary graph statistics: predicted vs. ground truth.", label="tab:graph_stats")
    figures.plot_graph_stats_bar(stats_summary_df, fig_dir / "graph_stats_bar.png")

    # ------------------------------------------------------------- Report
    text = report.generate_results_section(
        n_images=n,
        ged_stats=ged_stats,
        consistency_stats=consistency_stats,
        exec_pct=exec_pct,
        reason_pct=reason_pct,
        fidelity_mean=fidelity_mean,
        fidelity_method=fidelity_method,
        graph_stats_summary=stats_summary_df,
    )
    report.save_results_section(text, met_dir / "results_section.tex")

    print(f"\nDone. Outputs written under: {args.output_dir.resolve()}")
    print(f"  Figures : {fig_dir}")
    print(f"  Tables  : {tab_dir}")
    print(f"  Metrics : {met_dir}")
    print(f"\nMean GED = {ged_stats['mean']:.3f} | Mean Consistency = {consistency_stats['mean']:.4f} "
          f"| Executability = {exec_pct:.2f}% | Fidelity = {fidelity_mean:.4f}")


def main(argv=None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
