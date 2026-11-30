"""
evaluate_attributes.py — CLEVR Attribute Evaluation
=====================================================
Compare Stage 3 ``attributes.json`` predictions against CLEVR scene ground truth.

Reports:
    shape_accuracy, color_accuracy, material_accuracy, size_accuracy, object_accuracy

Saves ``attribute_metrics.json``.

Usage:
    python tools/eval/evaluate_attributes.py \\
        --attributes outputs/run_xxx/03_attributes/attributes.json \\
        --masks_json outputs/run_xxx/02_segmentation/masks.json \\
        --clevr_scenes data/CLEVR_v1.0/scenes/CLEVR_val_scenes.json \\
        --image_name CLEVR_val_000000.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def _bbox_from_clevr_pixel_coords(px: float, py: float, img_w: int = 320, img_h: int = 240, radius: float = 28.0) -> List[float]:
    """Approximate 2D bbox from CLEVR center pixel (objects are ~fixed size)."""
    return [px - radius, py - radius, px + radius, py + radius]


def _bbox_iou(a: List[float], b: List[float]) -> float:
    xa1, ya1, xa2, ya2 = a
    xb1, yb1, xb2, yb2 = b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (xa2 - xa1) * (ya2 - ya1) + (xb2 - xb1) * (yb2 - yb1) - inter
    return inter / union if union > 0 else 0.0


def _load_gt_objects(
    clevr_scenes_path: Path,
    image_name: str,
) -> List[dict]:
    with open(clevr_scenes_path) as f:
        scenes = json.load(f)

    if isinstance(scenes, dict) and "scenes" in scenes:
        scenes = scenes["scenes"]

    for scene in scenes:
        fname = scene.get("image_filename", "")
        if fname == image_name or fname.endswith(image_name):
            return scene.get("objects", [])
    raise ValueError(f"No CLEVR scene found for image {image_name!r} in {clevr_scenes_path}")


def _match_predictions_to_gt(
    predictions: List[dict],
    mask_bboxes: Dict[str, List[float]],
    gt_objects: List[dict],
    image_size: Tuple[int, int],
) -> List[Tuple[dict, dict]]:
    """Greedy IoU matching between predictions and GT objects."""
    img_h, img_w = image_size
    gt_bboxes = []
    for obj in gt_objects:
        px, py, _ = obj["pixel_coords"]
        gt_bboxes.append(_bbox_from_clevr_pixel_coords(px, py, img_w, img_h))

    pairs: List[Tuple[dict, dict]] = []
    used_gt: set = set()

    for pred in predictions:
        obj_id = pred["id"]
        pred_bbox = mask_bboxes.get(obj_id)
        if pred_bbox is None:
            continue

        best_iou, best_j = 0.0, -1
        for j, gt_bbox in enumerate(gt_bboxes):
            if j in used_gt:
                continue
            iou = _bbox_iou(pred_bbox, gt_bbox)
            if iou > best_iou:
                best_iou, best_j = iou, j

        if best_j >= 0 and best_iou >= 0.05:
            used_gt.add(best_j)
            pairs.append((pred, gt_objects[best_j]))

    return pairs


def evaluate(
    attributes_path: Path,
    masks_json_path: Path,
    clevr_scenes_path: Path,
    image_name: str,
    output_path: Optional[Path] = None,
) -> dict:
    with open(attributes_path) as f:
        attr_data = json.load(f)
    with open(masks_json_path) as f:
        masks_data = json.load(f)

    predictions = attr_data.get("objects", [])
    mask_bboxes = {m["id"]: m["bbox"] for m in masks_data.get("masks", [])}
    image_size = tuple(masks_data.get("image_size", [480, 640]))

    gt_objects = _load_gt_objects(clevr_scenes_path, image_name)
    pairs = _match_predictions_to_gt(predictions, mask_bboxes, gt_objects, image_size)

    metrics = {
        "image_name": image_name,
        "num_predictions": len(predictions),
        "num_gt_objects": len(gt_objects),
        "num_matched": len(pairs),
        "shape_correct": 0,
        "color_correct": 0,
        "material_correct": 0,
        "size_correct": 0,
        "object_correct": 0,
        "per_object": [],
    }

    for pred, gt in pairs:
        shape_ok = pred.get("shape") == gt.get("shape")
        color_ok = pred.get("color") == gt.get("color")
        material_ok = pred.get("material") == gt.get("material")
        size_ok = pred.get("size") == gt.get("size")
        all_ok = shape_ok and color_ok and material_ok and size_ok

        metrics["shape_correct"] += int(shape_ok)
        metrics["color_correct"] += int(color_ok)
        metrics["material_correct"] += int(material_ok)
        metrics["size_correct"] += int(size_ok)
        metrics["object_correct"] += int(all_ok)

        metrics["per_object"].append({
            "id": pred.get("id"),
            "predicted": {
                "object_name": pred.get("object_name"),
                "shape": pred.get("shape"),
                "color": pred.get("color"),
                "material": pred.get("material"),
                "size": pred.get("size"),
            },
            "ground_truth": {
                "shape": gt.get("shape"),
                "color": gt.get("color"),
                "material": gt.get("material"),
                "size": gt.get("size"),
            },
            "correct": {
                "shape": shape_ok,
                "color": color_ok,
                "material": material_ok,
                "size": size_ok,
                "all": all_ok,
            },
        })

    n = max(metrics["num_matched"], 1)
    metrics["shape_accuracy"] = round(metrics["shape_correct"] / n, 4)
    metrics["color_accuracy"] = round(metrics["color_correct"] / n, 4)
    metrics["material_accuracy"] = round(metrics["material_correct"] / n, 4)
    metrics["size_accuracy"] = round(metrics["size_correct"] / n, 4)
    metrics["object_accuracy"] = round(metrics["object_correct"] / n, 4)

    if output_path is None:
        output_path = attributes_path.parent / "attribute_metrics.json"
    output_path = Path(output_path)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    p = argparse.ArgumentParser(description="Evaluate CLEVR attribute predictions")
    p.add_argument("--attributes", required=True, help="Path to attributes.json")
    p.add_argument("--masks_json", required=True, help="Path to masks.json from Stage 2")
    p.add_argument("--clevr_scenes", required=True, help="CLEVR scenes JSON file")
    p.add_argument("--image_name", required=True, help="CLEVR image filename e.g. CLEVR_val_000000.png")
    p.add_argument("--output", default=None, help="Output path (default: attribute_metrics.json beside attributes)")
    args = p.parse_args()

    metrics = evaluate(
        Path(args.attributes),
        Path(args.masks_json),
        Path(args.clevr_scenes),
        args.image_name,
        Path(args.output) if args.output else None,
    )

    print(json.dumps({
        "shape_accuracy": metrics["shape_accuracy"],
        "color_accuracy": metrics["color_accuracy"],
        "material_accuracy": metrics["material_accuracy"],
        "size_accuracy": metrics["size_accuracy"],
        "object_accuracy": metrics["object_accuracy"],
        "num_matched": metrics["num_matched"],
    }, indent=2))


if __name__ == "__main__":
    main()
