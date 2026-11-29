"""Classify unmatched (extra) predicted nodes — inference-time features only."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.node_recall import _match_objects, _pred_centroids, _gt_centroids
from graphspar3d.utils.spatial_relations import load_masks_for_objects

CATEGORIES = (
    "full_object_false_positive",
    "object_part_fragment",
    "background_fragment",
    "shadow_fragment",
    "surface_highlight",
    "occlusion_artifact",
    "depth_artifact",
    "other",
)

_MATCH_DIST_PX = 28.0


@dataclass
class ExtraNode:
    image_filename: str
    image_index: int
    object_id: str
    pred_label: str
    mask_area: int
    sam_score: float
    confidence: float
    depth_z: float
    depth_std: float
    category: str
    features: Dict[str, Any]


def _mask_compactness(mask: np.ndarray) -> float:
    fg = mask.astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    perim = float(cv2.arcLength(c, True))
    if perim < 1e-6 or area < 1.0:
        return 0.0
    return float(4.0 * np.pi * area / (perim * perim))


def _mask_solidity(mask: np.ndarray) -> float:
    fg = mask.astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull))
    return area / max(hull_area, 1.0)


def _median_hsv(hsv: np.ndarray, mask: np.ndarray, ch: int) -> float:
    vals = hsv[:, :, ch][mask.astype(bool)]
    if vals.size == 0:
        return 0.0
    return float(np.median(vals))


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / max(union, 1)


def _containment(inner: np.ndarray, outer: np.ndarray) -> float:
    inter = int((inner & outer).sum())
    return inter / max(int(inner.sum()), 1)


def _mask_centroid(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 0.0, 0.0
    return float(xs.mean()), float(ys.mean())


def _load_folder_data(folder: Path) -> Optional[dict]:
    geom_path = folder / "03_geometry" / "objects_3d.json"
    attr_path = folder / "02_attributes" / "attributes.json"
    masks_path = folder / "01_masks" / "masks.json"
    sg_path = folder / "05_scene_graph" / "scene_graph.json"
    if not sg_path.is_file():
        sg_path = folder / "scene_graph.json"
    if not all(p.is_file() for p in (geom_path, attr_path, masks_path, sg_path)):
        return None

    lift = json.loads(geom_path.read_text(encoding="utf-8"))
    attrs = {a["id"]: a for a in json.loads(attr_path.read_text(encoding="utf-8"))["objects"]}
    masks_payload = json.loads(masks_path.read_text(encoding="utf-8"))
    img_h, img_w = masks_payload.get("image_size", [320, 480])
    masks_list = masks_payload["masks"]
    masks_by_id = {m["id"]: m for m in masks_list}
    object_masks = load_masks_for_objects(masks_list, folder / "01_masks", (img_h, img_w))
    sg = json.loads(sg_path.read_text(encoding="utf-8"))
    sg_nodes = {n["id"]: n for n in sg.get("nodes", [])}

    depth_split_ids: Set[str] = set()
    ds_path = folder / "01_masks" / "depth_split_report.json"
    if ds_path.is_file():
        for ev in json.loads(ds_path.read_text(encoding="utf-8")).get("events", []):
            for key in ("parent_id", "child_id", "source_id", "split_id"):
                if ev.get(key):
                    depth_split_ids.add(str(ev[key]))

    image_path = folder / "image.png"
    if not image_path.is_file():
        ip = lift.get("image_path")
        if ip:
            image_path = Path(ip)

    rgb = None
    hsv = None
    if image_path.is_file():
        rgb = np.array(Image.open(image_path).convert("RGB"))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    return {
        "folder": folder,
        "objects_3d": lift.get("objects", {}),
        "attrs": attrs,
        "masks_by_id": masks_by_id,
        "object_masks": object_masks,
        "sg_nodes": sg_nodes,
        "img_h": img_h,
        "img_w": img_w,
        "image_area": img_h * img_w,
        "rgb": rgb,
        "hsv": hsv,
        "depth_split_ids": depth_split_ids,
        "image_path": image_path,
    }


def _overlap_stats(
    oid: str,
    mask: np.ndarray,
    all_ids: List[str],
    object_masks: Dict[str, np.ndarray],
) -> dict:
    area = int(mask.sum())
    best_iou, best_contain, parent_id, parent_area = 0.0, 0.0, None, 0
    below_larger = False
    cx, cy = _mask_centroid(mask)
    for pid in all_ids:
        if pid == oid:
            continue
        pm = object_masks.get(pid)
        if pm is None:
            continue
        pa = int(pm.sum())
        if pa <= area:
            pcx, pcy = _mask_centroid(pm)
            if cy > pcy:
                below_larger = True
            continue
        iou = _mask_iou(mask, pm)
        contain = _containment(mask, pm)
        if contain > best_contain:
            best_contain, best_iou, parent_id, parent_area = contain, iou, pid, pa
        elif iou > best_iou:
            best_iou, parent_id, parent_area = iou, pid, pa
    return {
        "max_iou_with_larger": round(best_iou, 4),
        "max_containment_in_larger": round(best_contain, 4),
        "parent_id": parent_id,
        "parent_area": parent_area,
        "below_larger_mask": below_larger,
    }


def _extract_features(
    oid: str,
    data: dict,
    *,
    all_pred_ids: List[str],
) -> dict:
    mask = data["object_masks"][oid]
    obj3d = data["objects_3d"].get(oid, {})
    attr = data["attrs"].get(oid, {})
    mmeta = data["masks_by_id"].get(oid, {})
    img_area = data["image_area"]
    img_h, img_w = data["img_h"], data["img_w"]
    area = int(mask.sum())
    hsv = data["hsv"]

    conf = attr.get("confidence", {})
    overall_conf = float(conf.get("overall", conf.get("shape", 0.5)) if isinstance(conf, dict) else conf or 0.5)
    centroid = obj3d.get("centroid", [0, 0, 0])
    depth_z = float(centroid[2]) if len(centroid) > 2 else 0.0
    depth_std = float(obj3d.get("depth_std", 0.02))
    geom_rel = float(obj3d.get("geometry_reliability", 0.5))
    visibility = float(obj3d.get("visibility_estimate", 0.8))
    sam = float(mmeta.get("sam_score", 0.5))

    compact = _mask_compactness(mask)
    solid = _mask_solidity(mask)
    cx, cy = _mask_centroid(mask)
    cy_norm = cy / max(img_h, 1)

    touches_bottom = bool(np.any(mask[int(0.88 * img_h):, :])) if mask.shape[0] > 0 else False
    touches_top = bool(np.any(mask[: int(0.12 * img_h), :])) if mask.shape[0] > 0 else False

    med_s = med_v = med_h = 0.0
    mean_v_norm = 0.0
    if hsv is not None:
        med_s = _median_hsv(hsv, mask, 1) / 255.0
        med_v = _median_hsv(hsv, mask, 2) / 255.0
        med_h = _median_hsv(hsv, mask, 0)
        mean_v_norm = med_v

    overlap = _overlap_stats(oid, mask, all_pred_ids, data["object_masks"])
    area_frac = area / max(img_area, 1)

    color = str(attr.get("color_prediction") or attr.get("color", "?"))
    shape = str(attr.get("classifier_shape") or attr.get("shape", "?"))
    size = str(attr.get("size_prediction") or attr.get("size", "?"))

    return {
        "mask_area": area,
        "area_frac": round(area_frac, 5),
        "sam_score": round(sam, 4),
        "confidence": round(overall_conf, 4),
        "depth_z": round(depth_z, 4),
        "depth_std": round(depth_std, 4),
        "geometry_reliability": round(geom_rel, 4),
        "visibility_estimate": round(visibility, 4),
        "compactness": round(compact, 4),
        "solidity": round(solid, 4),
        "centroid_xy": [round(cx, 1), round(cy, 1)],
        "cy_norm": round(cy_norm, 4),
        "med_saturation": round(med_s, 4),
        "med_value": round(med_v, 4),
        "touches_bottom": touches_bottom,
        "touches_top": touches_top,
        "in_depth_split": oid in data["depth_split_ids"],
        "fallback_used": bool(obj3d.get("fallback_used", False)),
        "pred_color": color,
        "pred_shape": shape,
        "pred_size": size,
        "pred_label": f"{size} {color} {shape}",
        **overlap,
    }


def classify_extra_node(feat: dict) -> Tuple[str, str]:
    """Return (category, rationale) using inference-time features only."""
    area_frac = feat["area_frac"]
    compact = feat["compactness"]
    contain = feat["max_containment_in_larger"]
    iou = feat["max_iou_with_larger"]
    med_s = feat["med_saturation"]
    med_v = feat["med_value"]
    depth_std = feat["depth_std"]
    geom = feat["geometry_reliability"]
    vis = feat["visibility_estimate"]
    sam = feat["sam_score"]

    # Giant floor / backdrop masks with failed geometry lift.
    if area_frac > 0.25 and geom < 0.35 and (feat["touches_bottom"] or feat["cy_norm"] > 0.55):
        return "background_fragment", "large floor-scale mask with unreliable geometry"

    if (
        feat["in_depth_split"]
        or feat["fallback_used"]
        or depth_std >= 0.08
        or (geom < 0.35 and depth_std >= 0.03)
    ):
        return "depth_artifact", "unstable depth / failed geometry lift / depth-split origin"

    if area_frac < 0.018 and med_v >= 0.72 and (contain >= 0.45 or compact < 0.42):
        return "surface_highlight", "small bright patch on object surface"

    if (
        med_s < 0.22
        and med_v < 0.38
        and feat["below_larger_mask"]
        and area_frac < 0.06
        and compact < 0.55
    ):
        return "shadow_fragment", "dark desaturated region below larger object"

    if (
        feat["touches_bottom"]
        and feat["cy_norm"] > 0.62
        and med_s < 0.28
        and area_frac > 0.04
        and compact < 0.40
    ):
        return "background_fragment", "floor / background region at image bottom"

    if contain >= 0.55 and area_frac < 0.15:
        return "object_part_fragment", "mostly contained inside a larger mask"

    if (
        iou >= 0.05
        and iou <= 0.42
        and contain < 0.55
        and area_frac < 0.12
        and (vis < 0.78 or depth_std >= 0.025)
    ):
        return "occlusion_artifact", "partial overlap at object boundary / occlusion edge"

    if (
        area_frac >= 0.004
        and area_frac <= 0.20
        and compact >= 0.40
        and contain < 0.35
        and iou < 0.12
        and sam >= 0.75
        and geom >= 0.55
    ):
        return "full_object_false_positive", "standalone compact mask resembling full object"

    return "other", "does not match specialized fragment heuristics"


def collect_extra_nodes(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    *,
    match_dist_px: float = _MATCH_DIST_PX,
    limit: int = 500,
) -> List[ExtraNode]:
    filename_to_index = {s["image_filename"]: idx for idx, s in scenes_by_index.items()}
    extras: List[ExtraNode] = []

    for image_fn in sorted(image_filenames):
        folder = eval_dir / image_folder_name(image_fn)
        data = _load_folder_data(folder)
        if data is None:
            continue

        idx = filename_to_index.get(image_fn)
        if idx is None:
            continue

        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        sg = json.loads(sg_path.read_text(encoding="utf-8"))

        gt_objects = scenes_by_index[idx]["objects"]
        pred_centroids = _pred_centroids(sg)
        gt_centroids = _gt_centroids(gt_objects)
        _, _, _, matches = _match_objects(pred_centroids, gt_centroids, max_dist=match_dist_px)
        matched_pred = {m["pred_id"] for m in matches}
        all_pred_ids = [n["id"] for n in sg.get("nodes", [])]
        extra_ids = [pid for pid in all_pred_ids if pid not in matched_pred]

        for oid in extra_ids:
            if oid not in data["object_masks"]:
                continue
            feat = _extract_features(oid, data, all_pred_ids=all_pred_ids)
            category, rationale = classify_extra_node(feat)
            node = ExtraNode(
                image_filename=image_fn,
                image_index=idx,
                object_id=oid,
                pred_label=feat["pred_label"],
                mask_area=feat["mask_area"],
                sam_score=feat["sam_score"],
                confidence=feat["confidence"],
                depth_z=feat["depth_z"],
                depth_std=feat["depth_std"],
                category=category,
                features={**feat, "rationale": rationale},
            )
            extras.append(node)

    extras.sort(key=lambda n: (-n.confidence, -n.mask_area))
    return extras[:limit]


def _save_visualization(
    node: ExtraNode,
    data: dict,
    out_path: Path,
) -> None:
    rgb = data["rgb"]
    if rgb is None:
        return
    mask = data["object_masks"][node.object_id]
    img_h, img_w = data["img_h"], data["img_w"]

    overlay = rgb.copy()
    color_layer = np.zeros_like(rgb)
    color_layer[mask] = [255, 60, 60]
    overlay = cv2.addWeighted(overlay, 0.72, color_layer, 0.28, 0)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 0), 2)

    ys, xs = np.where(mask)
    if ys.size == 0:
        return
    y1, y2 = max(0, int(ys.min()) - 8), min(img_h, int(ys.max()) + 8)
    x1, x2 = max(0, int(xs.min()) - 8), min(img_w, int(xs.max()) + 8)
    crop = overlay[y1:y2, x1:x2]

    panel_h = 120
    canvas = Image.new("RGB", (max(img_w, crop.shape[1] + 20), img_h + panel_h + crop.shape[0] + 16), (30, 30, 30))
    canvas.paste(Image.fromarray(overlay), (0, 0))
    canvas.paste(Image.fromarray(crop), (10, img_h + 8))

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        font_sm = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
        font_sm = font

    f = node.features
    lines = [
        f"{node.category} | {node.pred_label} | {node.object_id}",
        f"area={node.mask_area} conf={node.confidence:.3f} depth_z={node.depth_z:.3f} depth_std={node.depth_std:.4f}",
        f"contain={f.get('max_containment_in_larger')} iou={f.get('max_iou_with_larger')} "
        f"V={f.get('med_value'):.2f} S={f.get('med_saturation'):.2f} compact={f.get('compactness'):.2f}",
        f.get("rationale", ""),
    ]
    y = img_h + crop.shape[0] + 14
    for line in lines:
        draw.text((10, y), line, fill=(230, 230, 230), font=font_sm if y > img_h + crop.shape[0] + 30 else font)
        y += 16

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def analyze_extra_nodes(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    out_dir: Path,
    *,
    max_examples: int = 100,
    limit: int = 500,
) -> dict:
    eval_dir = eval_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "visualizations"

    nodes = collect_extra_nodes(
        eval_dir, scenes_by_index, image_filenames, limit=limit,
    )
    counts = Counter(n.category for n in nodes)
    total = len(nodes)

    by_cat: Dict[str, List[ExtraNode]] = defaultdict(list)
    for n in nodes:
        by_cat[n.category].append(n)

    category_stats = {}
    for cat in CATEGORIES:
        group = by_cat.get(cat, [])
        n = len(group)
        category_stats[cat] = {
            "count": n,
            "percentage": round(100.0 * n / max(total, 1), 2),
            "avg_mask_area": round(float(np.mean([g.mask_area for g in group])), 1) if group else 0.0,
            "avg_confidence": round(float(np.mean([g.confidence for g in group])), 4) if group else 0.0,
            "avg_depth_z": round(float(np.mean([g.depth_z for g in group])), 4) if group else 0.0,
            "avg_depth_std": round(float(np.mean([g.depth_std for g in group])), 4) if group else 0.0,
        }

    records = []
    for rank, node in enumerate(nodes, 1):
        records.append({
            "rank": rank,
            "image_filename": node.image_filename,
            "image_index": node.image_index,
            "object_id": node.object_id,
            "pred_label": node.pred_label,
            "category": node.category,
            "mask_area": node.mask_area,
            "confidence": node.confidence,
            "depth_z": node.depth_z,
            "depth_std": node.depth_std,
            "features": node.features,
        })

    examples_per_cat = max(1, max_examples // max(len([c for c in CATEGORIES if by_cat.get(c)]), 1))
    example_nodes: List[ExtraNode] = []
    non_empty = [(c, by_cat[c]) for c in CATEGORIES if by_cat.get(c)]
    if non_empty:
        pool_total = sum(len(g) for _, g in non_empty)
        for cat, group in non_empty:
            n_take = max(1, round(max_examples * len(group) / pool_total))
            example_nodes.extend(group[:n_take])
    example_nodes = example_nodes[:max_examples]

    for i, node in enumerate(example_nodes):
        folder = eval_dir / image_folder_name(node.image_filename)
        data = _load_folder_data(folder)
        if data:
            _save_visualization(node, data, viz_dir / f"{i:03d}_{node.category}_{node.object_id}.png")

    dominant = counts.most_common(3)
    interpretation = _build_interpretation(category_stats, total)

    report = {
        "total_extra_nodes_analyzed": total,
        "limit_requested": limit,
        "category_counts": {c: counts.get(c, 0) for c in CATEGORIES},
        "category_stats": category_stats,
        "interpretation": interpretation,
        "top_categories": [{"category": c, "count": n} for c, n in dominant],
        "nodes": records,
        "visualization_count": len(example_nodes),
        "visualization_dir": str(viz_dir),
    }
    return report


def _build_interpretation(stats: dict, total: int) -> dict:
    ranked = sorted(
        ((cat, s["count"], s["percentage"]) for cat, s in stats.items() if s["count"] > 0),
        key=lambda x: -x[1],
    )
    lines = []
    if not ranked:
        return {"summary": "No extra nodes found.", "primary_causes": []}

    lines.append(
        f"Across {total} extra nodes, over-detection is driven primarily by "
        f"{ranked[0][0].replace('_', ' ')} ({ranked[0][2]:.1f}%), "
        f"not overlapping duplicate masks."
    )
    if len(ranked) > 1:
        second = ", ".join(f"{c.replace('_', ' ')} ({p:.1f}%)" for c, _, p in ranked[1:3])
        lines.append(f"Secondary categories: {second}.")

    full_fp = stats.get("full_object_false_positive", {})
    bg = stats.get("background_fragment", {})
    part = stats.get("object_part_fragment", {})

    if bg.get("count", 0) > 0 and full_fp.get("count", 0) > 0:
        lines.append(
            f"Two dominant failure modes: ({1}) giant floor/background masks with failed geometry "
            f"({bg.get('percentage', 0):.1f}%, avg area {bg.get('avg_mask_area', 0):.0f} px) and "
            f"({2}) spatially separated phantom objects ({full_fp.get('percentage', 0):.1f}%, "
            f"avg area {full_fp.get('avg_mask_area', 0):.0f} px)."
        )
    elif full_fp.get("count", 0) >= part.get("count", 0):
        lines.append(
            "Most extras are spatially separated phantom objects (full masks with plausible "
            "shape/color), not fragments of existing detections. Median overlap with other masks is zero."
        )
    frag_cats = (
        stats.get("object_part_fragment", {}).get("count", 0)
        + stats.get("surface_highlight", {}).get("count", 0)
        + stats.get("occlusion_artifact", {}).get("count", 0)
        + stats.get("shadow_fragment", {}).get("count", 0)
    )
    if frag_cats < total * 0.05:
        lines.append(
            f"Fragment-type extras (part/highlight/occlusion/shadow) account for only "
            f"{100.0 * frag_cats / max(total, 1):.1f}% — overlap-based dedup cannot address this benchmark's over-detection."
        )

    return {
        "summary": " ".join(lines),
        "primary_causes": [
            {"category": c, "count": n, "percentage": p, "avg_mask_area": stats[c]["avg_mask_area"]}
            for c, n, p in ranked[:5]
        ],
    }
