#!/usr/bin/env python3
"""Verify CLEVR / CoGenT dataset layout: dirs, questions JSON, image counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths

# Splits required for a passing smoke check (override via --splits if needed)
DEFAULT_CHECKS = [
    ("clevr", "val"),
    ("cogent", "valA"),
    ("cogent", "valB"),
]


def _unique_images_in_questions(questions_file: Path) -> set[str]:
    with open(questions_file, encoding="utf-8") as f:
        payload = json.load(f)
    questions = payload.get("questions", payload)
    return {q["image_filename"] for q in questions if q.get("image_filename")}


def _png_count(images_dir: Path) -> int:
    return sum(1 for _ in images_dir.glob("*.png"))


def verify_pair(dataset: str, split: str, cfg: dict) -> dict:
    images_dir, questions_file, scenes_file = resolve_paths(dataset, split, cfg)
    q_images = _unique_images_in_questions(questions_file)
    png_n = _png_count(images_dir)
    q_n = len(q_images)
    missing = sorted(fn for fn in q_images if not (images_dir / fn).is_file())
    ok = png_n == q_n and not missing
    return {
        "dataset": dataset,
        "split": split,
        "images_dir": str(images_dir),
        "questions_file": str(questions_file),
        "scenes_file": str(scenes_file) if scenes_file else "-",
        "png_count": png_n,
        "question_images": q_n,
        "missing_on_disk": len(missing),
        "ok": ok,
        "error": None if ok else (
            f"png={png_n} vs unique_q={q_n}, missing_files={len(missing)}"
        ),
    }


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description="Verify CLEVR / CoGenT data layout")
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr.yaml")
    p.add_argument(
        "--checks",
        nargs="*",
        default=None,
        help="Pairs like clevr:val cogent:valB (default: val + cogent valA/valB)",
    )
    args = p.parse_args()
    cfg = load_clevr_config(args.config)

    if args.checks:
        checks = []
        for item in args.checks:
            ds, sp = item.split(":", 1)
            checks.append((ds.strip(), sp.strip()))
    else:
        checks = DEFAULT_CHECKS

    rows = []
    failed = False
    for dataset, split in checks:
        try:
            rows.append(verify_pair(dataset, split, cfg))
        except FileNotFoundError as exc:
            failed = True
            rows.append({
                "dataset": dataset,
                "split": split,
                "ok": False,
                "error": str(exc),
            })

    hdr = f"{'dataset':<8} {'split':<8} {'png':>7} {'q_img':>7} {'miss':>5} {'scenes':<6} {'status'}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r.get("ok"):
            print(
                f"{r['dataset']:<8} {r['split']:<8} {r['png_count']:>7} "
                f"{r['question_images']:>7} {r['missing_on_disk']:>5} "
                f"{'yes' if r['scenes_file'] != '-' else 'no':<6} OK"
            )
        else:
            failed = True
            print(f"{r['dataset']:<8} {r['split']:<8} {'-':>7} {'-':>7} {'-':>5} {'-':<6} FAIL")
            print(f"  -> {r.get('error', 'unknown')}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
