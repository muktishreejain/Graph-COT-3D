#!/usr/bin/env python
"""Generate a folder of qualitative scene-graph examples (GT + predicted
diagrams) for a stratified sample of images, plus a manifest table of
per-image fidelity, GED, and one example question/answer.

Selection is stratified by fidelity rank (evenly spaced percentiles), not
hand-picked, so it reflects the real fidelity/GED relationship rather than
manufacturing a cleaner trend than the data supports.

Example
-------
    python tools/paper/generate_qualitative_examples.py --root outputs/clevr_spatialocc_10k/full \\
        --n 25 --output-dir results/qualitative_examples
"""

from __future__ import annotations

import argparse
from pathlib import Path

from graphspar3d.sg_quality_eval.io_utils import discover_pairs_from_flat_dirs, discover_pairs_from_root
from graphspar3d.sg_quality_eval.qualitative import build_qualitative_examples, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--pred-dir", type=Path, default=None)
    parser.add_argument("--gt-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=25, help="Number of stratified examples (default: 25).")
    parser.add_argument("--output-dir", type=Path, default=Path("results/qualitative_examples"))
    args = parser.parse_args()

    if args.root is not None:
        pairs = discover_pairs_from_root(args.root)
    elif args.pred_dir is not None and args.gt_dir is not None:
        pairs = discover_pairs_from_flat_dirs(args.pred_dir, args.gt_dir)
    else:
        raise SystemExit("Provide either --root, or both --pred-dir and --gt-dir.")
    if not pairs:
        raise SystemExit("No matched (prediction, ground-truth) scene graph pairs were found.")

    print(f"[qualitative] {len(pairs)} pairs available; selecting {args.n} stratified examples ...")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df, full_corr = build_qualitative_examples(pairs, args.output_dir, n=args.n)
    write_manifest(df, args.output_dir, correlation=full_corr)

    print(f"Wrote {len(df)} examples to {args.output_dir.resolve()}")
    print(f"  Graphs   : {args.output_dir / 'graphs'}")
    print(f"  Manifest : {args.output_dir / 'qualitative_examples.csv'} / .tex")
    print(f"  Gallery  : {args.output_dir / 'README.md'}")
    print(f"Full-dataset (N={len(pairs)}) fidelity/GED correlation: {full_corr:.3f}")


if __name__ == "__main__":
    main()
