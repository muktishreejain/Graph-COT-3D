"""Download the pretrained weights GraphSpaR3D uses into ``checkpoints/`` (pinned revisions).

Usage (from the repository root)::

    python tools/setup/download_checkpoints.py            # SAM 2.1, VGGT-1B, DINOv2 ViT-B/14
    python tools/setup/download_checkpoints.py --qwen     # + Qwen2.5-VL-3B-Instruct (optional)
    python tools/setup/download_checkpoints.py --dry-run  # show what is missing / would be fetched

Components that are already present are skipped. The GraphSpaR3D shape head
(``checkpoints/shape_classifier_best.pth``) is not downloaded here; see ``checkpoints/README.md``.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAM2_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"
HF = {
    # name: (repo_id, revision or None, mode, relative target)
    "vggt": ("facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9", "cache", "vggt"),
    "dinov2": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415", "local", "dinov2_vitb14"),
    "qwen": ("Qwen/Qwen2.5-VL-3B-Instruct", None, "local", "qwen/Qwen2.5-VL-3B"),
}


def _present(path: Path) -> bool:
    return path.is_file() or (path.is_dir() and any(path.rglob("*.safetensors")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    ap.add_argument("--qwen", action="store_true", help="also download Qwen2.5-VL-3B-Instruct (~7.5 GB)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = args.checkpoints_dir

    sam2 = root / "sam2" / "sam2.1_hiera_small.pt"
    if _present(sam2):
        print(f"[skip] SAM 2.1 Hiera-S: {sam2}")
    else:
        print(f"[get ] SAM 2.1 Hiera-S <- {SAM2_URL}")
        if not args.dry_run:
            sam2.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(SAM2_URL, sam2)

    wanted = ["vggt", "dinov2"] + (["qwen"] if args.qwen else [])
    for name in wanted:
        repo, rev, mode, rel = HF[name]
        target = root / rel
        if _present(target):
            print(f"[skip] {repo}: {target}")
            continue
        print(f"[get ] {repo} (revision {rev or 'latest'}) -> {target}")
        if args.dry_run:
            continue
        from huggingface_hub import snapshot_download

        if mode == "cache":
            snapshot_download(repo_id=repo, revision=rev, cache_dir=str(target))
        else:
            snapshot_download(repo_id=repo, revision=rev, local_dir=str(target))

    shape = root / "shape_classifier_best.pth"
    print(f"[{'ok  ' if shape.is_file() else 'todo'}] shape head: {shape} (see checkpoints/README.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
