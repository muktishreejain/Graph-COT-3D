"""Analyze unmatched GT objects at stage-01 mask proposal."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from graphspar3d.benchmark.analysis.mask_association_strategies import MATCH_DIST_PX, PredMask, match_masks_to_gt_two_pass
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.node_recall import _gt_centroids
from graphspar3d.utils.spatial_relations import load_masks_for_objects

MATCH_DIST_PX = MATCH_DIST_PX
BORDER_MARGIN_PX = 36
_CENTROID_MISMATCH_MAX_PX = 80.0
_GT_DISK_RADIUS = {"small": 18, "large": 28}


@dataclass
class MissedGTRecord:
    image_filename: str
    image_index: int
    gt_index: int
    label: str
    size: str
    color: str
    shape: str
    pixel_x: float
    pixel_y: float
    pixel_depth: float
    nearest_pred_dist_px: float
    nearest_pred_id: str
    num_objects_in_front: int
    is_behind_other: bool
    near_border: bool
    border_dist_px: float
    visibility_class: str
    gt_point_in_any_mask: bool
    gt_disk_overlap_max: float
    overlapping_mask_ids: List[str]
    centroid_mismatch_overlap: bool
    failure_mode: str


def _bbox_centroid(bbox: List[float]) -> Tuple[float, float]:
    return (float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0


def _border_distance(px: float, py: float, img_w: int, img_h: int) -> float:
    return float(min(px, py, img_w - 1 - px, img_h - 1 - py))


def _visibility_class(num_in_front: int, gt_disk_overlap: float, gt_point_in_mask: bool) -> str:
    if num_in_front == 0:
        return "fully_visible"
    if gt_disk_overlap >= 0.15 or gt_point_in_mask:
        return "partially_visible"
    return "heavily_occluded"


def _failure_mode(
    nearest_dist: float,
    gt_point_in_mask: bool,
    gt_disk_overlap: float,
    centroid_mismatch: bool,
) -> str:
    if centroid_mismatch:
        return "mask_overlaps_centroid_mismatch"
    if gt_point_in_mask or gt_disk_overlap >= 0.35:
        return "mask_overlap_low_centroid_match"
    if nearest_dist <= MATCH_DIST_PX:
        return "centroid_match_failed_other"
    return "no_sam_proposal_near_gt"


def _gt_disk_mask(px: float, py: float, size: str, img_h: int, img_w: int) -> np.ndarray:
    r = _GT_DISK_RADIUS.get(size, 22)
    yy, xx = np.ogrid[:img_h, :img_w]
    return ((xx - px) ** 2 + (yy - py) ** 2) <= r ** 2


def _mask_disk_iou(mask: np.ndarray, disk: np.ndarray) -> float:
    inter = int((mask & disk).sum())
    if inter == 0:
        return 0.0
    union = int((mask | disk).sum())
    return inter / max(union, 1)


def collect_missed_gt_records(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    *,
    match_dist_px: float = MATCH_DIST_PX,
) -> List[MissedGTRecord]:
    filename_to_index = {s["image_filename"]: idx for idx, s in scenes_by_index.items()}
    records: List[MissedGTRecord] = []

    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        masks_path = folder / "01_masks" / "masks.json"
        if not masks_path.is_file():
            continue
        payload = json.loads(masks_path.read_text(encoding="utf-8"))
        masks_list = payload.get("masks", [])
        img_h, img_w = payload.get("image_size", [320, 480])
        object_masks = load_masks_for_objects(masks_list, folder / "01_masks", (img_h, img_w))

        idx = filename_to_index.get(image_fn)
        if idx is None:
            continue
        scene = scenes_by_index[idx]
        gt_objects = scene["objects"]
        rels = scene.get("relationships", {})
        front_rels = rels.get("front", [[] for _ in gt_objects])

        pred = [
            PredMask(pred_id=m["id"], mask=object_masks[m["id"]], bbox=m["bbox"])
            for m in masks_list
            if m["id"] in object_masks
        ]
        gt_centroids = _gt_centroids(gt_objects)
        gt_points = [(gi, gx, gy) for gi, gx, gy in gt_centroids]
        _, _, _, matches = match_masks_to_gt_two_pass(pred, gt_points, max_dist=match_dist_px)
        pred_centroids = [
            (m.pred_id, (float(m.bbox[0]) + float(m.bbox[2])) / 2,
             (float(m.bbox[1]) + float(m.bbox[3])) / 2)
            for m in pred
        ]
        matched_gt = {m["gt_index"] for m in matches}

        for gi, obj in enumerate(gt_objects):
            if gi in matched_gt:
                continue
            px, py, pz = [float(v) for v in obj["pixel_coords"]]
            ix, iy = int(round(px)), int(round(py))

            nearest_id, nearest_dist = "", 999.0
            for pid, pcx, pcy in pred_centroids:
                d = float(np.hypot(px - pcx, py - pcy))
                if d < nearest_dist:
                    nearest_dist, nearest_id = d, pid

            num_in_front = len(front_rels[gi]) if gi < len(front_rels) else 0
            disk = _gt_disk_mask(px, py, obj.get("size", "small"), img_h, img_w)
            overlapping_ids: List[str] = []
            gt_point_in_mask = False
            max_disk_iou = 0.0
            centroid_mismatch = False

            for m in masks_list:
                mid = m["id"]
                mask = object_masks.get(mid)
                if mask is None:
                    continue
                if 0 <= iy < img_h and 0 <= ix < img_w and mask[iy, ix]:
                    gt_point_in_mask = True
                    overlapping_ids.append(mid)
                iou = _mask_disk_iou(mask, disk)
                if iou > max_disk_iou:
                    max_disk_iou = iou
                if iou >= 0.10:
                    if mid not in overlapping_ids:
                        overlapping_ids.append(mid)
                    mcx, mcy = _bbox_centroid(m["bbox"])
                    cd = float(np.hypot(px - mcx, py - mcy))
                    if cd > match_dist_px and cd <= _CENTROID_MISMATCH_MAX_PX:
                        centroid_mismatch = True

            border_dist = _border_distance(px, py, img_w, img_h)
            vis = _visibility_class(num_in_front, max_disk_iou, gt_point_in_mask)
            mode = _failure_mode(nearest_dist, gt_point_in_mask, max_disk_iou, centroid_mismatch)

            records.append(MissedGTRecord(
                image_filename=image_fn,
                image_index=idx,
                gt_index=gi,
                label=f"{obj['size']} {obj['color']} {obj['shape']}",
                size=obj.get("size", ""),
                color=obj.get("color", ""),
                shape=obj.get("shape", ""),
                pixel_x=round(px, 1),
                pixel_y=round(py, 1),
                pixel_depth=round(pz, 3),
                nearest_pred_dist_px=round(nearest_dist, 2),
                nearest_pred_id=nearest_id,
                num_objects_in_front=num_in_front,
                is_behind_other=num_in_front > 0,
                near_border=border_dist < BORDER_MARGIN_PX,
                border_dist_px=round(border_dist, 1),
                visibility_class=vis,
                gt_point_in_any_mask=gt_point_in_mask,
                gt_disk_overlap_max=round(max_disk_iou, 4),
                overlapping_mask_ids=overlapping_ids,
                centroid_mismatch_overlap=centroid_mismatch,
                failure_mode=mode,
            ))
    return records


def summarize_missed_gt(records: List[MissedGTRecord]) -> dict:
    n = len(records)
    if n == 0:
        return {"total": 0}

    def pct(k: int) -> float:
        return round(100.0 * k / n, 1)

    vis = Counter(r.visibility_class for r in records)
    return {
        "total_missed_gt": n,
        "visibility": {
            "fully_visible": {"count": vis["fully_visible"], "pct": pct(vis["fully_visible"])},
            "partially_visible": {"count": vis["partially_visible"], "pct": pct(vis["partially_visible"])},
            "heavily_occluded": {"count": vis["heavily_occluded"], "pct": pct(vis["heavily_occluded"])},
        },
        "behind_other_object": {
            "count": sum(1 for r in records if r.is_behind_other),
            "pct": pct(sum(1 for r in records if r.is_behind_other)),
        },
        "small_objects": {
            "count": sum(1 for r in records if r.size == "small"),
            "pct": pct(sum(1 for r in records if r.size == "small")),
        },
        "near_image_border": {
            "count": sum(1 for r in records if r.near_border),
            "pct": pct(sum(1 for r in records if r.near_border)),
        },
        "sam_mask_covers_gt_point": {
            "count": sum(1 for r in records if r.gt_point_in_any_mask),
            "pct": pct(sum(1 for r in records if r.gt_point_in_any_mask)),
        },
        "sam_mask_overlaps_gt_disk": {
            "count": sum(1 for r in records if r.gt_disk_overlap_max >= 0.15),
            "pct": pct(sum(1 for r in records if r.gt_disk_overlap_max >= 0.15)),
        },
        "centroid_mismatch_despite_overlap": {
            "count": sum(1 for r in records if r.centroid_mismatch_overlap),
            "pct": pct(sum(1 for r in records if r.centroid_mismatch_overlap)),
        },
        "failure_modes": dict(Counter(r.failure_mode for r in records).most_common()),
        "size_histogram": dict(Counter(r.size for r in records)),
        "shape_histogram": dict(Counter(r.shape for r in records)),
        "nearest_pred_dist_px": {
            "mean": round(float(np.mean([r.nearest_pred_dist_px for r in records])), 2),
            "p50": round(float(np.percentile([r.nearest_pred_dist_px for r in records], 50)), 2),
            "p90": round(float(np.percentile([r.nearest_pred_dist_px for r in records], 90)), 2),
        },
    }


def render_missed_gt_example(
    record: MissedGTRecord,
    *,
    image_path: Path,
    eval_folder: Path,
    out_path: Path,
    crop_size: int = 200,
) -> None:
    img = np.array(Image.open(image_path).convert("RGB"))
    img_h, img_w = img.shape[:2]
    payload = json.loads((eval_folder / "01_masks" / "masks.json").read_text(encoding="utf-8"))
    masks_list = payload.get("masks", [])
    object_masks = load_masks_for_objects(masks_list, eval_folder / "01_masks", (img_h, img_w))

    overlay = img.copy().astype(np.float32)
    for mid in record.overlapping_mask_ids[:6]:
        mask = object_masks.get(mid)
        if mask is None:
            continue
        color = np.array([255, 64, 64], dtype=np.float32)
        overlay[mask] = 0.55 * overlay[mask] + 0.45 * color
    vis = np.clip(overlay, 0, 255).astype(np.uint8)

    cx, cy = int(round(record.pixel_x)), int(round(record.pixel_y))
    half = crop_size // 2
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(img_w, cx + half)
    y2 = min(img_h, cy + half)
    crop = vis[y1:y2, x1:x2].copy()

    pil = Image.fromarray(crop)
    draw = ImageDraw.Draw(pil)
    lx, ly = cx - x1, cy - y1
    r = _GT_DISK_RADIUS.get(record.size, 22)
    draw.ellipse((lx - r, ly - r, lx + r, ly + r), outline=(0, 255, 0), width=2)
    draw.line((lx - 8, ly, lx + 8, ly), fill=(0, 255, 0), width=2)
    draw.line((lx, ly - 8, lx, ly + 8), fill=(0, 255, 0), width=2)

    if record.nearest_pred_id:
        for m in masks_list:
            if m["id"] == record.nearest_pred_id:
                ncx, ncy = _bbox_centroid(m["bbox"])
                draw.ellipse(
                    (ncx - x1 - 6, ncy - y1 - 6, ncx - x1 + 6, ncy - y1 + 6),
                    outline=(255, 255, 0), width=2,
                )
                break

    caption = (
        f"{record.label} | {record.failure_mode}\n"
        f"vis={record.visibility_class} behind={record.is_behind_other} "
        f"border={record.near_border} small={record.size=='small'}\n"
        f"nearest={record.nearest_pred_dist_px:.0f}px overlap={record.gt_disk_overlap_max:.2f} "
        f"masks={len(record.overlapping_mask_ids)}"
    )
    canvas = Image.new("RGB", (crop_size, crop_size + 52), (24, 24, 24))
    canvas.paste(pil.resize((crop_size, crop_size)), (0, 0))
    draw2 = ImageDraw.Draw(canvas)
    draw2.multiline_text((4, crop_size + 2), caption, fill=(230, 230, 230), spacing=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def generate_examples(
    records: List[MissedGTRecord],
    *,
    eval_dir: Path,
    clevr_images_dir: Path,
    out_dir: Path,
    limit: int = 100,
) -> List[str]:
    # Prioritize informative cases: overlap failures first, then far misses
    priority = {
        "mask_overlaps_centroid_mismatch": 0,
        "mask_overlap_low_centroid_match": 1,
        "no_sam_proposal_near_gt": 2,
        "centroid_match_failed_other": 3,
    }
    ordered = sorted(
        records,
        key=lambda r: (priority.get(r.failure_mode, 9), -r.gt_disk_overlap_max, -r.nearest_pred_dist_px),
    )
    saved: List[str] = []
    for i, rec in enumerate(ordered[:limit]):
        image_path = clevr_images_dir / rec.image_filename
        folder = eval_dir / image_folder_name(rec.image_filename)
        if not image_path.is_file():
            continue
        fname = f"{i:03d}_{rec.image_filename.replace('.png','')}_gt{rec.gt_index:02d}.png"
        out_path = out_dir / fname
        render_missed_gt_example(rec, image_path=image_path, eval_folder=folder, out_path=out_path)
        saved.append(str(out_path))
    return saved
