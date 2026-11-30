"""
Build CLEVR shape crop dataset from scene JSON + rendered images.

Output layout::

    datasets/clevr_shapes/
      train/{cube,sphere,cylinder}/*.png
      val/{cube,sphere,cylinder}/*.png
      dataset_stats.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES

logger = logging.getLogger(__name__)

# Half side of square crop (pixels) — CLEVR images are 480×320 (W×H).
CROP_HALF = {"small": 38, "large": 62}


def clevr_object_bbox(obj: dict, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Square crop centered on CLEVR ``pixel_coords`` [x, y, depth]."""
    x, y, _ = obj["pixel_coords"]
    half = CROP_HALF.get(obj.get("size", "large"), 50)
    if obj.get("shape") == "cylinder":
        half = int(half * 1.05)
    x1 = max(0, int(round(x - half)))
    y1 = max(0, int(round(y - half)))
    x2 = min(img_w, int(round(x + half)))
    y2 = min(img_h, int(round(y + half)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid crop for object: {obj}")
    return x1, y1, x2, y2


def process_split(
    clevr_root: Path,
    output_root: Path,
    split: str,
    max_scenes: int | None,
) -> Counter:
    scenes_path = clevr_root / "scenes" / f"CLEVR_{split}_scenes.json"
    images_dir = clevr_root / "images" / split
    if not scenes_path.exists():
        raise FileNotFoundError(f"Missing scenes file: {scenes_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images dir: {images_dir}")

    logger.info("Loading %s …", scenes_path)
    with open(scenes_path, encoding="utf-8") as f:
        scenes = json.load(f)["scenes"]
    if max_scenes is not None:
        scenes = scenes[:max_scenes]

    counts: Counter = Counter()
    out_split = output_root / split
    for shape in CLEVR_SHAPES:
        (out_split / shape).mkdir(parents=True, exist_ok=True)

    for scene in tqdm(scenes, desc=f"CLEVR {split}", unit="scene"):
        img_name = scene["image_filename"]
        img_path = images_dir / img_name
        if not img_path.exists():
            logger.warning("Missing image %s — skip", img_path)
            continue

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            img_w, img_h = im.size

            for obj_idx, obj in enumerate(scene.get("objects", [])):
                shape = obj.get("shape")
                if shape not in CLEVR_SHAPES:
                    continue
                try:
                    x1, y1, x2, y2 = clevr_object_bbox(obj, img_w, img_h)
                    crop = im.crop((x1, y1, x2, y2))
                except ValueError as exc:
                    logger.debug("Skip object: %s", exc)
                    continue

                stem = img_name.replace(".png", "")
                out_name = f"{stem}_obj{obj_idx:02d}.png"
                crop.save(out_split / shape / out_name)
                counts[(split, shape)] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Create CLEVR shape crop dataset")
    parser.add_argument(
        "--clevr_root",
        type=Path,
        default=PROJECT_ROOT / "data" / "CLEVR_v1.0",
        help="CLEVR v1.0 root (images/, scenes/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "clevr_shapes",
        help="Output dataset root",
    )
    parser.add_argument(
        "--max_scenes",
        type=int,
        default=None,
        help="Limit scenes per split (for quick tests)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    clevr_root = args.clevr_root.resolve()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    all_counts: Counter = Counter()
    for split in ("train", "val"):
        split_counts = process_split(clevr_root, output_root, split, args.max_scenes)
        all_counts.update(split_counts)

    stats = {
        "clevr_root": str(clevr_root),
        "output": str(output_root),
        "max_scenes": args.max_scenes,
        "splits": {},
        "total_crops": sum(all_counts.values()),
    }
    for split in ("train", "val"):
        split_total = sum(v for (s, _), v in all_counts.items() if s == split)
        stats["splits"][split] = {
            "total": split_total,
            "per_class": {shape: all_counts[(split, shape)] for shape in CLEVR_SHAPES},
        }

    stats_path = output_root / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info("Dataset written to %s", output_root)
    for split in ("train", "val"):
        logger.info(
            "  %s: %d crops (cube=%d sphere=%d cylinder=%d)",
            split,
            stats["splits"][split]["total"],
            stats["splits"][split]["per_class"]["cube"],
            stats["splits"][split]["per_class"]["sphere"],
            stats["splits"][split]["per_class"]["cylinder"],
        )
    logger.info("Stats → %s", stats_path)


if __name__ == "__main__":
    main()
