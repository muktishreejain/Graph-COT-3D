"""Verify no byte-identical PNG images in a pipeline run directory."""

from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path


def find_duplicate_pngs(run_dir: Path) -> dict[str, list[str]]:
    run_dir = Path(run_dir)
    hashes: dict[str, list[str]] = defaultdict(list)
    for png in run_dir.rglob("*.png"):
        digest = hashlib.md5(png.read_bytes()).hexdigest()
        hashes[digest].append(str(png.relative_to(run_dir)))
    return {h: ps for h, ps in hashes.items() if len(ps) > 1}


def main() -> None:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if run_dir is None or not run_dir.exists():
        raise SystemExit("Usage: python tools/benchmark/verify_no_duplicate_images.py <run_dir>")
    dups = find_duplicate_pngs(run_dir)
    if dups:
        print(f"FAIL: {len(dups)} duplicate PNG group(s)")
        for h, paths in dups.items():
            print(f"  {h[:12]}: {paths}")
        sys.exit(1)
    count = len(list(run_dir.rglob("*.png")))
    print(f"OK: {count} PNGs, all unique (md5)")


if __name__ == "__main__":
    main()
