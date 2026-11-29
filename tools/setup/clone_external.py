"""Clone SAM 2 and VGGT into ``external/`` at the commits used for the paper (optionally install them).

Usage (from the repository root)::

    python tools/setup/clone_external.py              # clone + checkout pinned commits
    python tools/setup/clone_external.py --install    # ... and `pip install -e` both
    python tools/setup/clone_external.py --dry-run    # print what would be done

Already-cloned repositories are left in place. If one of them is checked out at a different commit,
the script warns but does not change it, unless ``--checkout`` is given.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXTERNAL = {
    "SAM2": {
        "url": "https://github.com/facebookresearch/sam2.git",
        "commit": "2b90b9f5ceec907a1c18123530e92e794ad901a4",
    },
    "VGGT": {
        "url": "https://github.com/facebookresearch/vggt.git",
        "commit": "a288dd0f14786c93483e45524328726ab7b1b4ce",
    },
}


def run(cmd: list[str], dry: bool, cwd: Path | None = None) -> str:
    """Run a command (or print it when ``dry``) and return its stdout."""
    print("$", " ".join(cmd))
    if dry:
        return ""
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--external-dir", type=Path, default=PROJECT_ROOT / "external")
    ap.add_argument("--install", action="store_true", help="pip install -e each repository after cloning")
    ap.add_argument("--checkout", action="store_true", help="force existing clones to the pinned commit")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    args.external_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in EXTERNAL.items():
        target = args.external_dir / name
        if not (target / ".git").exists():
            run(["git", "clone", spec["url"], str(target)], args.dry_run)
            run(["git", "-C", str(target), "checkout", spec["commit"]], args.dry_run)
        else:
            head = run(["git", "-C", str(target), "rev-parse", "HEAD"], args.dry_run)
            if head and head != spec["commit"]:
                if args.checkout:
                    run(["git", "-C", str(target), "fetch", "--quiet"], args.dry_run)
                    run(["git", "-C", str(target), "checkout", spec["commit"]], args.dry_run)
                else:
                    print(f"WARNING: {target} is at {head[:12]}, paper used {spec['commit'][:12]} "
                          "(re-run with --checkout to switch)")
            else:
                print(f"{name}: already at the pinned commit")
        if args.install:
            run([sys.executable, "-m", "pip", "install", "-e", str(target)], args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
