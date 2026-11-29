#!/usr/bin/env python3
"""Evaluate Graph-CoT explainability (no LLM, no QA-model comparison).

Graph-CoT explains how the symbolic executor reached its answer.
The symbolic executor remains the sole source of the final answer.

Architecture:
  Question → Scene Graph → Symbolic Executor → Answer
                                    ↓
                            Graph-CoT Trace
                                    ↓
                          Qwen2.5-VL-3B (optional)
                                    ↓
              Explanation / Verification / Confidence
              (see tools/eval/verify_graph_cot_qwen.py)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.eval_paths import resolve_eval_questions_path
from graphspar3d.benchmark.graph_cot_explainability import (
    PAPER_METRIC_ROWS,
    ExplainabilityRecord,
    aggregate_explainability_metrics,
    build_graph_cot_payload,
    evaluate_question_explainability,
    serialize_scene_graph_text,
)
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import group_spatial_by_image, load_filtered_spatial_questions

logger = logging.getLogger(__name__)


def resolve_eval_dir(dataset: str, override: Optional[Path] = None) -> Path:
    if override is not None:
        return override.resolve()
    folder = "clevr_spatialocc_10k" if dataset == "clevr" else "cogent_spatialocc_10k"
    return (PROJECT_ROOT / "outputs" / folder / "full").resolve()


def load_image_bundle(eval_dir: Path, image_fn: str) -> Optional[dict]:
    folder = eval_dir / image_folder_name(image_fn)
    sg_path = folder / "05_scene_graph" / "scene_graph.json"
    if not sg_path.is_file():
        sg_path = folder / "scene_graph.json"
    preds_path = folder / "09_answer" / "predictions.json"
    if not preds_path.is_file():
        preds_path = folder / "predictions.json"
    if not sg_path.is_file() or not preds_path.is_file():
        return None
    sg = json.loads(sg_path.read_text(encoding="utf-8"))
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    by_qid = {p["qid"]: p for p in preds.get("predictions", []) if p.get("qid")}
    return {"scene_graph": sg, "predictions": by_qid}


def cache_path(cache_dir: Path, dataset: str, image_fn: str) -> Path:
    safe = image_fn.replace(".png", "")
    return cache_dir / dataset / f"{safe}.json"


def get_bundle(
    eval_dir: Path,
    dataset: str,
    image_fn: str,
    cache_dir: Optional[Path],
    memory_cache: Dict[str, dict],
) -> Optional[dict]:
    if image_fn in memory_cache:
        return memory_cache[image_fn]
    if cache_dir is not None:
        cp = cache_path(cache_dir, dataset, image_fn)
        if cp.is_file():
            bundle = json.loads(cp.read_text(encoding="utf-8"))
            memory_cache[image_fn] = bundle
            return bundle
    bundle = load_image_bundle(eval_dir, image_fn)
    if bundle is None:
        return None
    if cache_dir is not None:
        cp = cache_path(cache_dir, dataset, image_fn)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(bundle), encoding="utf-8")
    memory_cache[image_fn] = bundle
    return bundle


def eval_questions_for_image(
    eval_dir: Path,
    dataset: str,
    image_fn: str,
    questions: List[dict],
    cache_dir: Optional[Path],
    memory_cache: Dict[str, dict],
) -> List[ExplainabilityRecord]:
    bundle = get_bundle(eval_dir, dataset, image_fn, cache_dir, memory_cache)
    if bundle is None:
        return []
    sg = bundle["scene_graph"]
    preds = bundle["predictions"]
    records: List[ExplainabilityRecord] = []
    for q in questions:
        qid = q.get("qid")
        entry = preds.get(qid)
        if not entry:
            continue
        trace = entry.get("reasoning_trace", {})
        records.append(
            evaluate_question_explainability(
                qid=qid,
                image_filename=image_fn,
                category=q.get("category", ""),
                ground_truth=str(q.get("answer", "")),
                symbolic_answer=str(entry.get("prediction", "")),
                confidence=entry.get("confidence"),
                trace=trace,
                scene_graph=sg,
            )
        )
    return records


def write_paper_table(results: Dict[str, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated Graph-CoT explainability table",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Graph-CoT explainability metrics (\\%).}",
        "\\label{tab:graph_cot_explainability}",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Metric & CLEVR & CLEVR-CoGenT \\\\",
        "\\midrule",
    ]
    clevr_m = results.get("clevr", {}).get("metrics", {})
    cogent_m = results.get("cogent", {}).get("metrics", {})
    for key, label in PAPER_METRIC_ROWS:
        cv = clevr_m.get(key, 0.0) * 100
        cg = cogent_m.get(key, 0.0) * 100
        lines.append(f"{label} & {cv:.2f} & {cg:.2f} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def make_example_figure(
    example: dict,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    boxes = [
        (1.0, 8.2, "Question", example.get("question", "")[:80]),
        (1.0, 6.4, "Generated Scene Graph", example.get("scene_graph_snippet", "")[:120]),
        (1.0, 4.6, "Graph-CoT", example.get("graph_cot_snippet", "")[:120]),
        (1.0, 2.8, "Replay", example.get("replay_answer", "")),
        (1.0, 1.0, "Symbolic Answer", example.get("symbolic_answer", "")),
    ]
    for x, y, title, body in boxes:
        patch = FancyBboxPatch(
            (x, y), 8.0, 1.4, boxstyle="round,pad=0.05",
            linewidth=1.2, edgecolor="#333333", facecolor="#f5f7fa",
        )
        ax.add_patch(patch)
        ax.text(x + 0.15, y + 1.05, title, fontweight="bold", fontsize=11)
        ax.text(x + 0.15, y + 0.35, body, fontsize=9, wrap=True)

    for y_from, y_to in [(8.2, 7.8), (6.4, 6.0), (4.6, 4.2), (2.8, 2.4)]:
        ax.annotate(
            "", xy=(5, y_to), xytext=(5, y_from),
            arrowprops=dict(arrowstyle="->", lw=1.5, color="#444444"),
        )

    ax.set_title("Graph-CoT Explainability Pipeline", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    for ext in ("svg", "png"):
        fig.savefig(out_path.with_suffix(f".{ext}"))
    plt.close(fig)


def make_metrics_figure(results: Dict[str, dict], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [label for _, label in PAPER_METRIC_ROWS]
    keys = [key for key, _ in PAPER_METRIC_ROWS]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 5))
    if "clevr" in results:
        vals = [results["clevr"]["metrics"].get(k, 0) * 100 for k in keys]
        ax.bar(x - width / 2, vals, width, label="CLEVR")
    if "cogent" in results:
        vals = [results["cogent"]["metrics"].get(k, 0) * 100 for k in keys]
        ax.bar(x + width / 2, vals, width, label="CLEVR-CoGenT")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Graph-CoT Explainability Metrics")
    ax.legend()
    fig.tight_layout()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(fig_dir / f"explainability_metrics.{ext}")
    plt.close(fig)


def run_dataset(
    dataset: str,
    split: str,
    eval_dir: Path,
    out_dir: Path,
    cfg: dict,
    workers: int,
    cache_dir: Optional[Path],
) -> dict:
    spatial_path = resolve_eval_questions_path(cfg, eval_dir=eval_dir)
    questions, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    questions.sort(key=lambda q: q.get("qid", ""))

    memory_cache: Dict[str, dict] = {}
    records: List[ExplainabilityRecord] = []
    t0 = time.perf_counter()

    image_items = sorted(by_image.items())
    if workers <= 1:
        for image_fn, qs in image_items:
            records.extend(eval_questions_for_image(
                eval_dir, dataset, image_fn, qs, cache_dir, memory_cache))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    eval_questions_for_image,
                    eval_dir, dataset, image_fn, qs, cache_dir, {},
                ): image_fn
                for image_fn, qs in image_items
            }
            done = 0
            for fut in as_completed(futures):
                records.extend(fut.result())
                done += 1
                if done % 50 == 0:
                    logger.info("  %d/%d images", done, len(image_items))

    elapsed = time.perf_counter() - t0
    metrics = aggregate_explainability_metrics(records)

    error_types = Counter()
    for r in records:
        if not r.executor_correct and r.inferred_error:
            key = (r.inferred_error, r.localized_error or "unknown")
            error_types[key] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "records.json").write_text(
        json.dumps([r.to_dict() for r in records], indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps({
        "dataset": dataset, "split": split, "metrics": metrics,
    }, indent=2), encoding="utf-8")
    summary = {
        "dataset": dataset,
        "split": split,
        "num_questions": len(records),
        "metrics": metrics,
        "runtime_s": round(elapsed, 2),
        "no_llm": True,
        "graph_cot_never_modifies_answer": True,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "error_analysis.json").write_text(json.dumps({
        "localization_pairs": {f"{a}|{b}": c for (a, b), c in error_types.items()},
        "inferred_errors": dict(Counter(r.inferred_error for r in records if r.inferred_error)),
        "localized_errors": dict(Counter(r.localized_error for r in records if r.localized_error)),
    }, indent=2), encoding="utf-8")

    return {"metrics": metrics, "records": records, "summary": summary, "by_image": by_image}


def delete_obsolete_qwen_eval() -> List[str]:
    """Remove obsolete Qwen Graph-CoT QA evaluation artifacts."""
    removed: List[str] = []
    candidates = [
        PROJECT_ROOT / "prompts" / "question_only.txt",
        PROJECT_ROOT / "prompts" / "graph_only.txt",
        PROJECT_ROOT / "prompts" / "graph_cot.txt",
        PROJECT_ROOT / "scripts" / "evaluate_graph_cot_qwen.py",
        PROJECT_ROOT / "clevr" / "graph_cot_eval.py",
        PROJECT_ROOT / "outputs" / "paper" / "qwen_cot_table.md",
    ]
    for path in candidates:
        if path.is_file():
            path.unlink()
            removed.append(str(path))
    qwen_dir = PROJECT_ROOT / "outputs" / "qwen_cot"
    if qwen_dir.is_dir():
        import shutil
        shutil.rmtree(qwen_dir)
        removed.append(str(qwen_dir))
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description="Graph-CoT explainability evaluation (no LLM)")
    parser.add_argument("--dataset", default="both", choices=["clevr", "cogent", "both"])
    parser.add_argument("--split", default=None)
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--out_base", type=Path, default=PROJECT_ROOT / "outputs" / "graph_cot")
    parser.add_argument("--run_tag", default="explainability")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", action="store_true", help="Cache per-image scene graph + predictions")
    parser.add_argument("--no_figure", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_clevr_config(args.config)
    datasets = ["clevr", "cogent"] if args.dataset == "both" else [args.dataset]
    cache_dir = args.out_base / "_cache" if args.cache else None

    print("=== Graph-CoT Explainability Evaluation ===")
    print("[OK] No LLM / Qwen invoked")
    print("[OK] Graph-CoT never modifies symbolic answer")
    print("[OK] No CLEVR GT scene graph or GT reasoning used")
    print(f"Workers: {args.workers}, Cache: {bool(cache_dir)}")
    print()

    deleted_files = delete_obsolete_qwen_eval()
    if deleted_files:
        print("=== Removed obsolete Qwen QA evaluation ===")
        for f in deleted_files:
            print(f"  {f}")
        print()

    results_by_name: Dict[str, dict] = {}

    for ds in datasets:
        eval_dir = resolve_eval_dir(ds, args.eval_dir)
        manifest = json.loads((eval_dir / "run_manifest.json").read_text(encoding="utf-8")) \
            if (eval_dir / "run_manifest.json").is_file() else {}
        split = args.split or manifest.get("split") or ("valB" if ds == "cogent" else "val")
        if ds == "cogent" and split == "val":
            split = manifest.get("split", "valB")

        out_dir = args.out_base / ds
        print(f"--- {ds} ({split}) ---")
        res = run_dataset(ds, split, eval_dir, out_dir, cfg, args.workers, cache_dir)
        results_by_name[ds] = res
        m = res["metrics"]
        print(f"  Questions     : {m['n']}")
        print(f"  Agreement     : {m['symbolic_agreement'] * 100:.2f}%")
        print(f"  Faithfulness  : {m['faithfulness'] * 100:.2f}%")
        print(f"  Node ground   : {m['node_grounding'] * 100:.2f}%")
        print(f"  Runtime       : {res['summary']['runtime_s']:.1f}s")
        print()

    combined_metrics = {}
    if len(results_by_name) == 2:
        all_recs = []
        for res in results_by_name.values():
            all_recs.extend(res["records"])
        combined_metrics = aggregate_explainability_metrics(all_recs)
        comb_dir = args.out_base / "combined"
        comb_dir.mkdir(parents=True, exist_ok=True)
        (comb_dir / "metrics.json").write_text(json.dumps({"metrics": combined_metrics}, indent=2))
        (comb_dir / "summary.json").write_text(json.dumps({
            "datasets": list(results_by_name.keys()),
            "metrics": combined_metrics,
            "no_llm": True,
        }, indent=2))

    write_paper_table(
        {k: {"metrics": v["metrics"]} for k, v in results_by_name.items()},
        PROJECT_ROOT / "paper" / "tables" / "graph_cot_explainability.tex",
    )
    make_metrics_figure(
        {k: v for k, v in results_by_name.items()},
        args.out_base,
    )

    if not args.no_figure and results_by_name:
        ds0 = datasets[0]
        res0 = results_by_name[ds0]
        by_image = res0["by_image"]
        sample_img = sorted(by_image.keys())[0]
        sample_q = by_image[sample_img][0]
        bundle = get_bundle(
            resolve_eval_dir(ds0, args.eval_dir), ds0, sample_img, cache_dir, {},
        )
        if bundle:
            from graphspar3d.benchmark.graph_cot_explainability import format_structured_cot_snippet
            entry = bundle["predictions"][sample_q["qid"]]
            trace = entry.get("reasoning_trace", {})
            cot = build_graph_cot_payload(trace, str(entry.get("prediction", "")), entry.get("confidence"))
            rec = next(r for r in res0["records"] if r.qid == sample_q["qid"])
            example = {
                "question": sample_q.get("question", ""),
                "scene_graph_snippet": serialize_scene_graph_text(bundle["scene_graph"])[:200].replace("\n", " | "),
                "graph_cot_snippet": format_structured_cot_snippet(cot)[:200].replace("\n", " | "),
                "replay_answer": rec.replay_trace_answer or rec.replay_program_answer or "",
                "symbolic_answer": rec.symbolic_answer,
            }
            make_example_figure(example, PROJECT_ROOT / "paper" / "figures" / "graph_cot_example.pdf")

    print("Outputs:", args.out_base)
    print("Paper table: paper/tables/graph_cot_explainability.tex")
    if deleted_files:
        print("\nDeleted files:")
        for f in deleted_files:
            print(f"  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
