#!/usr/bin/env python3
"""Qwen verification layer for Graph-CoT (explainability — does NOT change answers).

Pipeline:
  Graph-CoT Trace -> Qwen2.5-VL-3B -> Explanation / Verification / Confidence

The symbolic executor answer is fixed; Qwen only explains and verifies the trace.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.eval_paths import resolve_eval_questions_path
from graphspar3d.benchmark.graph_cot_explainability import evaluate_question_explainability
from graphspar3d.benchmark.graph_cot_qwen_verify import aggregate_verification_metrics, run_qwen_verification
from graphspar3d.benchmark.spatial_questions import (
    load_filtered_spatial_questions,
    select_balanced_questions_per_image,
    select_questions_per_category,
)
from evaluate_graph_cot import get_bundle, resolve_eval_dir  # sibling script in tools/eval

logger = logging.getLogger(__name__)


def _progress(msg: str) -> None:
    print(msg, flush=True)


def _load_partial(out_dir: Path) -> List[dict]:
    path = out_dir / "verifications.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def _save_partial(out_dir: Path, records: List[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verifications.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def run_verification(
    dataset: str,
    split: str,
    eval_dir: Path,
    out_dir: Path,
    cfg: dict,
    adapter,
    limit: int,
    balanced: bool,
    per_category: int,
    max_new_tokens: int,
    cache_dir: Optional[Path],
    resume: bool,
) -> dict:
    spatial_path = resolve_eval_questions_path(cfg, eval_dir=eval_dir)
    questions, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)

    if balanced:
        selected, sel_stats = select_balanced_questions_per_image(by_image)
    elif per_category > 0:
        selected, sel_stats = select_questions_per_category(questions, per_category)
    else:
        selected = sorted(questions, key=lambda q: q.get("qid", ""))
        sel_stats = None
    if limit > 0:
        selected = selected[:limit]

    if sel_stats:
        _progress(f"  Selection: {sel_stats}")

    records: List[dict] = _load_partial(out_dir) if resume else []
    done_qids: Set[str] = {r["qid"] for r in records if r.get("qid")}
    if resume and done_qids:
        _progress(f"  Resuming: {len(done_qids)} verifications already saved")

    memory_cache: Dict[str, dict] = {}
    t0 = time.perf_counter()
    n_total = len(selected)
    n_run = 0

    _progress(f"  Verifying {n_total} questions ({dataset}/{split})...")

    for i, q in enumerate(selected):
        qid = q.get("qid", "")
        if qid in done_qids:
            continue

        image_fn = q["image_filename"]
        bundle = get_bundle(eval_dir, dataset, image_fn, cache_dir, memory_cache)
        if bundle is None:
            _progress(f"  [{i + 1}/{n_total}] skip {qid} (missing artifacts)")
            continue
        entry = bundle["predictions"].get(qid)
        if not entry:
            _progress(f"  [{i + 1}/{n_total}] skip {qid} (no prediction)")
            continue

        sg = bundle["scene_graph"]
        trace = entry.get("reasoning_trace", {})
        symbolic_answer = str(entry.get("prediction", ""))

        _progress(f"  [{i + 1}/{n_total}] Qwen verify {qid} ...")
        t_q = time.perf_counter()

        struct = evaluate_question_explainability(
            qid=qid,
            image_filename=image_fn,
            category=q.get("category", ""),
            ground_truth=str(q.get("answer", "")),
            symbolic_answer=symbolic_answer,
            confidence=entry.get("confidence"),
            trace=trace,
            scene_graph=sg,
        )

        qwen = run_qwen_verification(
            adapter,
            q["question"],
            sg,
            trace,
            symbolic_answer,
            entry.get("confidence"),
            max_new_tokens,
        )

        dt = time.perf_counter() - t_q
        n_run += 1
        _progress(
            f"      done in {dt:.1f}s | valid={qwen.verification_valid} "
            f"conf={qwen.confidence} parse_ok={qwen.parse_ok}"
        )

        records.append({
            "qid": qid,
            "image_filename": image_fn,
            "category": q.get("category"),
            "question": q.get("question"),
            "symbolic_answer": symbolic_answer,
            "structurally_faithful": struct.faithful,
            "structural_agreement": struct.symbolic_agreement,
            "qwen_explanation": qwen.explanation,
            "qwen_verification_valid": qwen.verification_valid,
            "qwen_confidence": qwen.confidence,
            "qwen_parse_ok": qwen.parse_ok,
            "qwen_raw_preview": (qwen.raw_response or "")[:300],
            "inference_time_s": round(dt, 3),
        })
        done_qids.add(qid)
        _save_partial(out_dir, records)

    metrics = aggregate_verification_metrics(records)
    elapsed = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    if sel_stats:
        (out_dir / "question_selection.json").write_text(
            json.dumps(sel_stats, indent=2),
            encoding="utf-8",
        )
    (out_dir / "metrics.json").write_text(json.dumps({
        "dataset": dataset, "split": split, "metrics": metrics,
    }, indent=2), encoding="utf-8")
    summary = {
        "dataset": dataset,
        "split": split,
        "num_questions": len(records),
        "newly_verified": n_run,
        "metrics": metrics,
        "runtime_s": round(elapsed, 2),
        "symbolic_answer_unchanged": True,
        "role": "explanation_verification_only",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"metrics": metrics, "summary": summary, "records": records}


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen Graph-CoT verification (no answer generation)")
    parser.add_argument("--dataset", default="clevr", choices=["clevr", "cogent", "both"])
    parser.add_argument("--split", default=None)
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--out_base", type=Path, default=PROJECT_ROOT / "outputs" / "graph_cot_qwen")
    parser.add_argument("--limit", type=int, default=0,
                        help="Cap total questions after category selection (0 = no extra cap)")
    parser.add_argument("--balanced", action="store_true",
                        help="Use 4 questions/image (1 per paper category) instead of --per_category")
    parser.add_argument("--per_category", type=int, default=200,
                        help="Sample N questions per raw category (default: 200, ~1000 total)")
    parser.add_argument("--all", action="store_true",
                        help="Use all questions (disables --per_category)")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip qids already in verifications.json")
    parser.add_argument("--no_resume", action="store_true", help="Start fresh (ignore partial outputs)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    from graphspar3d.explain.llm.qwen_adapter import QwenAdapter
    from graphspar3d.explain.llm.qwen_loader import load_models_yaml
    from graphspar3d.utils.checkpoint_paths import resolve_qwen_dir

    cfg = load_clevr_config(args.config)
    models_cfg = load_models_yaml()
    local = resolve_qwen_dir(models_cfg)
    local_str = str(local) if (local / "config.json").exists() else None
    model_id = models_cfg.get("qwen", {}).get("model_id", "Qwen/Qwen2.5-VL-3B-Instruct")
    resume = args.resume or not args.no_resume
    per_category = 0 if args.all or args.balanced else args.per_category

    _progress("=== Graph-CoT -> Qwen Verification ===")
    _progress("Symbolic answer: FIXED (Qwen does not generate answers)")
    _progress(f"Model: {model_id}")
    if args.balanced:
        _progress("Selection: balanced 4/image (~2000 per dataset)")
    elif per_category > 0:
        _progress(f"Selection: {per_category} questions per category (~1000 per dataset)")
    else:
        _progress("Selection: all questions")
    _progress("Loading Qwen (first inference may take ~10-30s per question)...")
    _progress("")

    adapter = QwenAdapter(model_id=model_id, local_path=local_str, device=args.device, load_on_init=True)
    if not adapter.available:
        print(f"ERROR: Qwen unavailable: {adapter.last_error}", file=sys.stderr)
        return 1
    _progress("Qwen loaded.")

    cache_dir = PROJECT_ROOT / "outputs" / "graph_cot" / "_cache" if args.cache else None
    datasets = ["clevr", "cogent"] if args.dataset == "both" else [args.dataset]

    for ds in datasets:
        eval_dir = resolve_eval_dir(ds, args.eval_dir)
        manifest = json.loads((eval_dir / "run_manifest.json").read_text(encoding="utf-8")) \
            if (eval_dir / "run_manifest.json").is_file() else {}
        split = args.split or manifest.get("split") or ("valB" if ds == "cogent" else "val")
        if ds == "cogent" and split == "val":
            split = manifest.get("split", "valB")

        out_dir = args.out_base / ds
        _progress(f"--- {ds} ---")
        res = run_verification(
            ds, split, eval_dir, out_dir, cfg, adapter,
            args.limit, args.balanced, per_category,
            args.max_new_tokens, cache_dir, resume,
        )
        m = res["metrics"]
        _progress(f"  Questions              : {m['n']}")
        _progress(f"  Parse success          : {m.get('parse_success_rate', 0) * 100:.1f}%")
        _progress(f"  Qwen verification rate : {m.get('qwen_verification_valid_rate', 0) * 100:.1f}%")
        _progress(f"  Alignment w/ structure : {m.get('verification_alignment_rate', 0) * 100:.1f}%")
        _progress(f"  Mean Qwen confidence   : {m.get('mean_qwen_confidence')}")
        _progress(f"  Runtime                : {res['summary']['runtime_s']:.1f}s")
        _progress("")

    _progress(f"Outputs: {args.out_base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
