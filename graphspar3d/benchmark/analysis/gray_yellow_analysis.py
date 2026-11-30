"""Analyze gray→yellow color misclassifications with multi-region HSV measurement."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from graphspar3d.benchmark.attribute_eval import _gt_centroids, _match_pairs, _node_attr, _pred_centroids
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.psg3d.graph.scene_graph_builder import classify_color_with_confidence
from graphspar3d.musep.perception.crop_hygiene import load_mask_bool, prepare_scene_bbox_crop

_MATCH_DIST_PX = 28.0

_MASK_MODES = ("all_pixels", "center_only", "eroded", "top50_brightest")


@dataclass
class GrayYellowCase:
    image_filename: str
    image_index: int
    object_id: str
    gt_color: str
    pred_color: str
    color_confidence: float
    qid: Optional[str] = None
    category: Optional[str] = None


def _build_region_mask(fg: np.ndarray, mode: str) -> np.ndarray:
    """Subset of foreground mask for color measurement."""
    if not fg.any():
        return fg.copy()
    if mode == "all_pixels":
        return fg.copy()

    if mode == "eroded":
        area = int(fg.sum())
        k = max(3, int(round(np.sqrt(area) * 0.08)))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        eroded = cv2.erode(fg.astype(np.uint8), kernel) > 0
        if int(eroded.sum()) < 10:
            return fg.copy()
        return eroded

    if mode == "center_only":
        h, w = fg.shape
        ys, xs = np.where(fg)
        cy, cx = float(ys.mean()), float(xs.mean())
        radius = max(4.0, 0.30 * np.sqrt(int(fg.sum())))
        yy, xx = np.ogrid[:h, :w]
        center = fg & ((yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2)
        if int(center.sum()) < 10:
            dist = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
            thresh = max(2.0, 0.35 * float(dist[fg].max()) if fg.any() else 2.0)
            center = fg & (dist >= thresh)
        if int(center.sum()) < 10:
            return fg.copy()
        return center

    if mode == "top50_brightest":
        return fg.copy()

    return fg.copy()


def _apply_top50_brightest(fg: np.ndarray, crop_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2]
    vals = v[fg]
    if vals.size == 0:
        return fg.copy()
    thresh = float(np.percentile(vals, 50))
    bright = fg & (v >= thresh)
    if int(bright.sum()) < 10:
        return fg.copy()
    return bright


def measure_colors(
    crop_rgb: np.ndarray,
    crop_mask: np.ndarray,
) -> Dict[str, dict]:
    fg = crop_mask.astype(bool)
    results: Dict[str, dict] = {}
    for mode in _MASK_MODES:
        region = _build_region_mask(fg, mode)
        if mode == "top50_brightest":
            region = _apply_top50_brightest(fg, crop_rgb)
        color, conf = classify_color_with_confidence(crop_rgb, mask=region)
        results[mode] = {
            "color": color,
            "confidence": conf,
            "pixel_count": int(region.sum()),
        }
    return results


def _boundary_ring(fg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (boundary_ring, interior) masks."""
    if not fg.any():
        z = fg.copy()
        return z, z
    k = max(3, int(round(np.sqrt(int(fg.sum())) * 0.06)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(fg.astype(np.uint8), kernel) > 0
    boundary = fg & ~eroded
    interior = eroded
    return boundary, interior


def _region_hsv_stats(crop_rgb: np.ndarray, region: np.ndarray) -> dict:
    if int(region.sum()) < 1:
        return {"n": 0, "median_h": 0, "median_s": 0, "median_v": 0, "yellow_hue_frac": 0.0}
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0][region].astype(np.float32)
    s = hsv[:, :, 1][region].astype(np.float32)
    v = hsv[:, :, 2][region].astype(np.float32)
    yellow_dist = np.minimum(np.abs(h - 28), 180 - np.abs(h - 28))
    return {
        "n": int(region.sum()),
        "median_h": round(float(np.median(h)), 2),
        "median_s": round(float(np.median(s)), 2),
        "median_v": round(float(np.median(v)), 2),
        "yellow_hue_frac": round(float((yellow_dist < 18).mean()), 4),
        "low_sat_frac": round(float((s < 45).mean()), 4),
        "dark_frac": round(float((v < 55).mean()), 4),
    }


def _load_object_data(folder: Path, obj_id: str) -> Optional[dict]:
    masks_json = folder / "01_masks" / "masks.json"
    if not masks_json.is_file():
        return None
    payload = json.loads(masks_json.read_text(encoding="utf-8"))
    img_h, img_w = payload["image_size"]
    meta = next((m for m in payload["masks"] if m["id"] == obj_id), None)
    if not meta:
        return None
    masks_dir = folder / "01_masks"
    mask_path = masks_dir / meta.get("mask_path", f"masks/{obj_id}_mask.png").replace("\\", "/")
    if not mask_path.is_file():
        mask_path = masks_dir / "masks" / f"{obj_id}_mask.png"
    image_path = folder / "image.png"
    if not mask_path.is_file() or not image_path.is_file():
        return None

    full_image = np.array(Image.open(image_path).convert("RGB"))
    mask_full = load_mask_bool(mask_path, (img_h, img_w))
    bbox = meta.get("bbox", [0, 0, 1, 1])
    crop, metrics = prepare_scene_bbox_crop(full_image, mask_full, bbox, image_size=(img_h, img_w))
    x1, y1, x2, y2 = [int(v) for v in metrics["crop_box"]]
    crop_mask = mask_full[y1:y2, x1:x2]

    return {
        "full_image": full_image,
        "mask_full": mask_full,
        "crop_rgb": crop,
        "crop_mask": crop_mask,
        "bbox": bbox,
        "crop_box": (x1, y1, x2, y2),
    }


def _save_visualization(
    case: GrayYellowCase,
    obj_data: dict,
    measurements: Dict[str, dict],
    boundary_stats: dict,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    full = obj_data["full_image"]
    mask_full = obj_data["mask_full"]
    crop = obj_data["crop_rgb"]
    crop_mask = obj_data["crop_mask"]
    x1, y1, x2, y2 = obj_data["crop_box"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle(
        f"{case.image_filename} {case.object_id} | GT gray → pred {case.pred_color} "
        f"(conf {case.color_confidence:.3f})",
        fontsize=10,
    )

    ax = axes[0, 0]
    ax.imshow(full)
    overlay = np.zeros((*full.shape[:2], 4))
    overlay[mask_full] = [1, 0, 0, 0.35]
    ax.imshow(overlay)
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="cyan", linewidth=2))
    ax.set_title("Original + mask")
    ax.axis("off")

    ax = axes[0, 1]
    ax.imshow(mask_full, cmap="gray")
    ax.set_title("Object mask")
    ax.axis("off")

    ax = axes[0, 2]
    crop_vis = crop.copy()
    crop_vis[~crop_mask.astype(bool)] = (30, 30, 30)
    ax.imshow(crop_vis)
    ax.set_title("Cropped region")
    ax.axis("off")

    ax = axes[1, 0]
    vis = crop.copy()
    boundary, interior = _boundary_ring(crop_mask.astype(bool))
    vis[boundary] = (255, 80, 80)
    vis[~crop_mask.astype(bool)] = (30, 30, 30)
    ax.imshow(vis)
    ax.set_title("Boundary ring (red)")
    ax.axis("off")

    ax = axes[1, 1]
    ax.axis("off")
    lines = [
        "Color by mask region:",
    ]
    for mode in _MASK_MODES:
        m = measurements[mode]
        marker = "OK" if m["color"] == "gray" else "XX"
        lines.append(f"  [{marker}] {mode}: {m['color']} ({m['confidence']:.3f})")
    lines.extend([
        "",
        "Boundary vs interior:",
        f"  bnd yellow_frac={boundary_stats['boundary']['yellow_hue_frac']}",
        f"  int yellow_frac={boundary_stats['interior']['yellow_hue_frac']}",
        f"  bnd dark_frac={boundary_stats['boundary']['dark_frac']}",
    ])
    ax.text(0.02, 0.98, "\n".join(lines), va="top", fontsize=9, family="monospace")

    axes[1, 2].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def collect_filter_gray_yellow_episodes(
    attr_failure_json: Path,
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
) -> List[dict]:
    """Filter-level gray→yellow episodes from attribute failure analysis."""
    if not attr_failure_json.is_file():
        return []
    data = json.loads(attr_failure_json.read_text(encoding="utf-8"))
    episodes: List[dict] = []
    seen_qid: set = set()

    for row in data.get("top_100_examples", []):
        cc = row.get("color_confusion")
        if not cc or len(cc) != 2:
            continue
        pred_c, gt_c = cc[0], cc[1]
        if gt_c != "gray" or pred_c == "gray":
            continue
        qid = row.get("qid", "")
        if qid in seen_qid:
            continue
        seen_qid.add(qid)
        episodes.append(row)

    failures_path = attr_failure_json.parent / "failure_analysis.json"
    if failures_path.is_file():
        fails = json.loads(failures_path.read_text(encoding="utf-8")).get("failed_questions", [])
        for row in fails:
            if row.get("root_cause") != "C_attribute_filter":
                continue
            qid = row.get("qid", "")
            if qid in seen_qid:
                continue
            div = row.get("first_divergence") or {}
            fn = div.get("function", "")
            if "gray" not in fn:
                continue
            folder = eval_dir / image_folder_name(row["image_filename"])
            sg_path = folder / "05_scene_graph" / "scene_graph.json"
            if not sg_path.is_file():
                continue
            pred_graph = json.loads(sg_path.read_text(encoding="utf-8"))
            scene = scenes_by_index.get(row.get("image_index", -1))
            if not scene:
                continue
            gt_to_pred, pred_to_gt, _ = _build_match_map(pred_graph, scene["objects"])
            idx_nodes = _node_by_id(pred_graph)
            gt_pool = div.get("gt_after", [])
            pred_pool = div.get("pred_after", [])
            gt_i = _gt_obj_index(gt_pool[0]) if gt_pool else None
            target_pid = gt_to_pred.get(gt_i) if gt_i is not None else None
            selected_pid = pred_pool[0] if pred_pool else None
            pred_c = "unknown"
            if selected_pid and selected_pid in idx_nodes:
                pred_c = _node_attr(idx_nodes[selected_pid], "color")
            gt_c = "gray"
            if gt_i is not None:
                gt_c = str(scene["objects"][gt_i].get("color", "gray")).lower()
            if gt_c != "gray":
                continue
            if pred_c == "gray":
                continue
            seen_qid.add(qid)
            episodes.append({
                "qid": qid,
                "image_filename": row["image_filename"],
                "category": row.get("category"),
                "question": row.get("question"),
                "ground_truth": row.get("ground_truth"),
                "prediction": row.get("prediction"),
                "detail": {
                    "pred_selected": selected_pid,
                    "spatially_expected_pred": target_pid,
                    "divergence_function": fn,
                },
                "color_confusion": [pred_c, gt_c],
            })
    return episodes


def _build_match_map(
    pred_graph: dict,
    gt_objects: List[dict],
) -> Tuple[Dict[int, str], Dict[str, dict], List[Tuple[dict, dict]]]:
    from graphspar3d.benchmark.analysis.attribute_failure_analysis import _build_match_map as _bm
    return _bm(pred_graph, gt_objects)


def _gt_obj_index(node_id: str) -> Optional[int]:
    import re
    m = re.match(r"obj_(\d+)", str(node_id))
    return int(m.group(1)) if m else None


def _node_by_id(graph: dict) -> Dict[str, dict]:
    return {n["id"]: n for n in graph.get("nodes", [])}


def collect_gray_yellow_cases(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    *,
    include_remeasured: bool = True,
) -> Tuple[List[GrayYellowCase], List[GrayYellowCase]]:
    """Return (failures gray→yellow, correct gray controls).

    A case is included when GT is gray and either the scene-graph prediction or
    a fresh HSV re-measurement on the SAM crop yields yellow.
    """
    failures: List[GrayYellowCase] = []
    correct: List[GrayYellowCase] = []
    seen_fail: set = set()

    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            continue
        pred_graph = json.loads(sg_path.read_text(encoding="utf-8"))
        idx = int(image_fn.replace("CLEVR_val_", "").replace(".png", ""))
        scene = scenes_by_index.get(idx)
        if not scene:
            continue

        pred_list = _pred_centroids(pred_graph)
        gt_list = _gt_centroids(scene["objects"])
        pairs = _match_pairs(pred_list, gt_list, _MATCH_DIST_PX)
        idx_nodes = {n["id"]: n for n in pred_graph.get("nodes", [])}

        color_eval = {}
        ce_path = folder / "02_attributes" / "color_eval.json"
        if ce_path.is_file():
            color_eval = json.loads(ce_path.read_text(encoding="utf-8"))

        for pnode, gobj in pairs:
            gt_c = str(gobj.get("color", "")).lower()
            if gt_c != "gray":
                continue
            pid = pnode["id"]
            node = idx_nodes.get(pid, pnode)
            pred_c = _node_attr(node, "color")
            ce = color_eval.get(pid, {})
            conf = float(ce.get("color_confidence", node.get("confidence", {}).get("color", 0)))

            remeasured = pred_c
            if include_remeasured:
                obj_data = _load_object_data(folder, pid)
                if obj_data:
                    remeasured = measure_colors(
                        obj_data["crop_rgb"], obj_data["crop_mask"],
                    )["all_pixels"]["color"]

            is_failure = pred_c == "yellow" or remeasured == "yellow"
            key = (image_fn, pid)
            case = GrayYellowCase(
                image_filename=image_fn,
                image_index=idx,
                object_id=pid,
                gt_color=gt_c,
                pred_color=pred_c if pred_c == "yellow" else remeasured,
                color_confidence=conf,
            )
            if is_failure:
                if key not in seen_fail:
                    seen_fail.add(key)
                    failures.append(case)
            elif pred_c == "gray" and remeasured == "gray":
                correct.append(case)

    failures.sort(key=lambda c: -c.color_confidence)
    return failures, correct


def analyze_gray_yellow_failures(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    out_dir: Path,
    *,
    max_failures: int = 100,
) -> dict:
    eval_dir = eval_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "visualizations"

    failures, correct = collect_gray_yellow_cases(eval_dir, scenes_by_index, image_filenames)
    sample_failures = failures[:max_failures]

    records: List[dict] = []
    fix_counts = {m: 0 for m in _MASK_MODES}
    interior_fix = 0
    boundary_yellow_higher = 0

    fail_boundary_yf: List[float] = []
    fail_interior_yf: List[float] = []
    ok_boundary_yf: List[float] = []
    ok_interior_yf: List[float] = []

    for i, case in enumerate(sample_failures):
        folder = eval_dir / image_folder_name(case.image_filename)
        obj_data = _load_object_data(folder, case.object_id)
        if not obj_data:
            continue

        crop = obj_data["crop_rgb"]
        crop_mask = obj_data["crop_mask"]
        fg = crop_mask.astype(bool)
        measurements = measure_colors(crop, crop_mask)
        boundary, interior = _boundary_ring(fg)
        bstats = {
            "boundary": _region_hsv_stats(crop, boundary),
            "interior": _region_hsv_stats(crop, interior),
        }

        for mode in _MASK_MODES:
            if measurements[mode]["color"] == "gray":
                fix_counts[mode] += 1

        eroded_gray = measurements["eroded"]["color"] == "gray"
        center_gray = measurements["center_only"]["color"] == "gray"
        if eroded_gray or center_gray:
            interior_fix += 1

        if bstats["boundary"]["yellow_hue_frac"] > bstats["interior"]["yellow_hue_frac"]:
            boundary_yellow_higher += 1
        fail_boundary_yf.append(bstats["boundary"]["yellow_hue_frac"])
        fail_interior_yf.append(bstats["interior"]["yellow_hue_frac"])

        _save_visualization(case, obj_data, measurements, bstats, viz_dir / f"{i:03d}_{case.qid or case.object_id}.png")

        records.append({
            "rank": i + 1,
            "image_filename": case.image_filename,
            "object_id": case.object_id,
            "pred_color": case.pred_color,
            "color_confidence": case.color_confidence,
            "measurements": measurements,
            "boundary_interior_stats": bstats,
            "fixed_by_eroded": measurements["eroded"]["color"] == "gray",
            "fixed_by_center": measurements["center_only"]["color"] == "gray",
            "fixed_by_top50": measurements["top50_brightest"]["color"] == "gray",
            "fixed_by_interior_either": eroded_gray or center_gray,
        })

    control_stats: List[dict] = []
    for case in correct[: min(len(correct), max(len(sample_failures), 50))]:
        folder = eval_dir / image_folder_name(case.image_filename)
        obj_data = _load_object_data(folder, case.object_id)
        if not obj_data:
            continue
        fg = obj_data["crop_mask"].astype(bool)
        boundary, interior = _boundary_ring(fg)
        bstats = {
            "boundary": _region_hsv_stats(obj_data["crop_rgb"], boundary),
            "interior": _region_hsv_stats(obj_data["crop_rgb"], interior),
        }
        ok_boundary_yf.append(bstats["boundary"]["yellow_hue_frac"])
        ok_interior_yf.append(bstats["interior"]["yellow_hue_frac"])
        control_stats.append({
            "image_filename": case.image_filename,
            "object_id": case.object_id,
            "boundary_interior_stats": bstats,
            "all_pixels": measure_colors(obj_data["crop_rgb"], obj_data["crop_mask"])["all_pixels"],
        })

    n = len(records)
    def _mean(xs: List[float]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    report = {
        "note": (
            "The attribute-failure confusion matrix reported 95 gray→yellow pairs, but that "
            "counts the same object repeatedly across multiple failed questions per scene. "
            "Only 11 unique spatially matched GT-gray objects are predicted yellow in the full eval."
        ),
        "total_gray_yellow_in_eval": len(failures),
        "analyzed_top_n": n,
        "total_correct_gray": len(correct),
        "fix_rates": {
            mode: {
                "fixed": fix_counts[mode],
                "rate_pct": round(100.0 * fix_counts[mode] / max(n, 1), 2),
            }
            for mode in _MASK_MODES
        },
        "interior_combined_fix": {
            "fixed": interior_fix,
            "rate_pct": round(100.0 * interior_fix / max(n, 1), 2),
            "description": "eroded OR center_only predicts gray",
        },
        "shadow_boundary_hypothesis": {
            "failures_boundary_yellow_hue_higher_than_interior": boundary_yellow_higher,
            "failures_boundary_yellow_hue_higher_pct": round(100.0 * boundary_yellow_higher / max(n, 1), 2),
            "failures_mean_boundary_yellow_frac": _mean(fail_boundary_yf),
            "failures_mean_interior_yellow_frac": _mean(fail_interior_yf),
            "correct_gray_mean_boundary_yellow_frac": _mean(ok_boundary_yf),
            "correct_gray_mean_interior_yellow_frac": _mean(ok_interior_yf),
            "boundary_minus_interior_yellow_frac_failures": round(
                _mean(fail_boundary_yf) - _mean(fail_interior_yf), 4,
            ),
            "boundary_minus_interior_yellow_frac_correct": round(
                _mean(ok_boundary_yf) - _mean(ok_interior_yf), 4,
            ),
        },
        "records": records,
        "control_sample": control_stats[:30],
    }
    return report


def write_gray_yellow_report_md(report: dict, path: Path) -> None:
    n = report["analyzed_top_n"]
    fr = report["fix_rates"]
    sh = report["shadow_boundary_hypothesis"]
    ic = report["interior_combined_fix"]
    lines = [
        "# Gray → Yellow Failure Analysis",
        "",
        report.get("note", ""),
        "",
        f"- Total unique gray→yellow matched objects in full eval: **{report['total_gray_yellow_in_eval']}**",
        f"- Analyzed (top by confidence): **{n}**",
        f"- Correct gray controls in eval: **{report['total_correct_gray']}**",
        "",
        "## Fix rate by mask region (re-classify with HSV)",
        "",
        f"| Region | Fixed | Rate |",
        f"|--------|------:|-----:|",
    ]
    for mode in _MASK_MODES:
        lines.append(f"| {mode} | {fr[mode]['fixed']} | {fr[mode]['rate_pct']}% |")
    lines.extend([
        f"| interior (eroded OR center) | {ic['fixed']} | {ic['rate_pct']}% |",
        "",
        "## Shadow / boundary hypothesis",
        "",
        f"- Failures where boundary has higher yellow-hue fraction than interior: "
        f"**{sh['failures_boundary_yellow_hue_higher_than_interior']}** ({sh['failures_boundary_yellow_hue_higher_pct']}%)",
        f"- Mean yellow-hue fraction — failures boundary: **{sh['failures_mean_boundary_yellow_frac']}**, "
        f"interior: **{sh['failures_mean_interior_yellow_frac']}**",
        f"- Mean yellow-hue fraction — correct gray boundary: **{sh['correct_gray_mean_boundary_yellow_frac']}**, "
        f"interior: **{sh['correct_gray_mean_interior_yellow_frac']}**",
        f"- Boundary−interior gap (failures vs correct): **{sh['boundary_minus_interior_yellow_frac_failures']}** vs "
        f"**{sh['boundary_minus_interior_yellow_frac_correct']}**",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
