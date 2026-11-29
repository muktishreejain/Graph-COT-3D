"""Perception-quality audits: size, color, recall, duplicates, runtime."""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from graphspar3d.benchmark.attribute_eval import _match_pairs, _node_attr, _pred_centroids, _gt_centroids
from graphspar3d.benchmark.dataset_paths import resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.size_score import lateral_metric_size

_MATCH_DIST_PX = 28.0
_SIZE_PATHS = {
    "stage02_attributes": "models/attribute_classifier.py → predict_one (bbox lateral)",
    "vggt_size_eval": "perception/apply.py → estimate_size_from_3d_extent → 02_attributes/size_eval.json",
    "scene_graph_correction": "graph/scene_graph_builder.py → _infer_lateral_size → node.size + label",
}


def _read_json(path: Path) -> Optional[dict | list]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _confusion_matrix(pairs: List[Tuple[str, str]]) -> dict:
    labels = sorted(set(g for _, g in pairs) | set(p for p, _ in pairs))
    matrix = {g: {p: 0 for p in labels} for g in labels}
    for pred, gt in pairs:
        matrix.setdefault(gt, {p: 0 for p in labels})
        matrix[gt][pred] = matrix[gt].get(pred, 0) + 1
    return {"labels": labels, "matrix": matrix}


def _folder_paths(folder: Path) -> dict:
    sg = folder / "05_scene_graph" / "scene_graph.json"
    if not sg.is_file():
        sg = folder / "scene_graph.json"
    return {
        "scene_graph": sg,
        "attributes": folder / "02_attributes" / "attributes.json",
        "size_eval": folder / "02_attributes" / "size_eval.json",
        "objects_3d": folder / "03_geometry" / "objects_3d.json",
        "masks": folder / "01_masks" / "masks.json",
        "dedup": folder / "04_object_registry" / "dedup_report.json",
    }


def audit_size(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    match_dist_px: float = _MATCH_DIST_PX,
) -> dict:
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    rows: List[dict] = []
    before_pairs: List[Tuple[str, str]] = []
    after_pairs: List[Tuple[str, str]] = []
    pred_size_counts: Counter = Counter()
    gt_size_counts: Counter = Counter()

    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        paths = _folder_paths(folder)
        if not paths["scene_graph"].is_file():
            continue
        sg = json.loads(paths["scene_graph"].read_text(encoding="utf-8"))
        idx = by_image[image_fn][0]["image_index"]
        gt_objects = scenes_by_index[idx]["objects"]
        pred_nodes = _pred_centroids(sg)
        gt_nodes = _gt_centroids(gt_objects)
        pairs = _match_pairs(
            [(a, b, c, n) for a, b, c, n in pred_nodes],
            [(i, x, y, o) for i, x, y, o in gt_nodes],
            max_dist=match_dist_px,
        )

        attrs = _read_json(paths["attributes"]) or {}
        attr_by_id = {o["id"]: o for o in attrs.get("objects", [])}
        size_eval = {r["id"]: r for r in (_read_json(paths["size_eval"]) or [])}
        obj3d = (_read_json(paths["objects_3d"]) or {}).get("objects", {})
        if isinstance(obj3d, list):
            obj3d = {o["id"]: o for o in obj3d}
        masks = {m["id"]: m for m in (_read_json(paths["masks"]) or {}).get("masks", [])}

        for pnode, gobj in pairs:
            pid = pnode["id"]
            gt_size = str(gobj.get("size", "unknown")).lower()
            gt_size_counts[gt_size] += 1
            attr = attr_by_id.get(pid, {})
            vggt_row = size_eval.get(pid, {})
            o3 = obj3d.get(pid, {}) if isinstance(obj3d, dict) else {}
            extent = o3.get("extent", pnode.get("extent", [0, 0, 0]))
            mask_area = int(masks.get(pid, {}).get("area", masks.get(pid, {}).get("mask_area", 0)))

            stage02_size = str(attr.get("size") or attr.get("size_prediction", "unknown")).lower()
            vggt_size = str(vggt_row.get("size_prediction", stage02_size)).lower()
            final_size = str(pnode.get("size") or pnode.get("size_prediction", "unknown")).lower()
            pred_size_counts[final_size] += 1

            before_pairs.append((vggt_size, gt_size))
            after_pairs.append((final_size, gt_size))

            rows.append({
                "image_filename": image_fn,
                "image_index": idx,
                "object_id": pid,
                "gt_size": gt_size,
                "stage02_size": stage02_size,
                "vggt_size": vggt_size,
                "final_size": final_size,
                "vggt_lateral_extent": round(lateral_metric_size(extent), 6),
                "mask_area": mask_area,
                "extent": extent,
            })

    n_large_pred = pred_size_counts.get("large", 0)
    n_small_pred = pred_size_counts.get("small", 0)
    n_large_gt = gt_size_counts.get("large", 0)
    n_small_gt = gt_size_counts.get("small", 0)

    return {
        "code_paths": _SIZE_PATHS,
        "matched_objects": len(rows),
        "gt_size_distribution": dict(gt_size_counts),
        "pred_size_distribution": dict(pred_size_counts),
        "large_object_bias": {
            "pred_large_fraction": round(n_large_pred / max(n_large_pred + n_small_pred, 1), 4),
            "gt_large_fraction": round(n_large_gt / max(n_large_gt + n_small_gt, 1), 4),
            "systematically_favors_large": n_large_pred / max(n_large_pred + n_small_pred, 1)
            > n_large_gt / max(n_large_gt + n_small_gt, 1) + 0.05,
        },
        "both_classes_in_final_graphs": {
            "has_small": n_small_pred > 0,
            "has_large": n_large_pred > 0,
        },
        "confusion_before_scene_graph_correction": _confusion_matrix(before_pairs),
        "confusion_after_scene_graph_correction": _confusion_matrix(after_pairs),
        "accuracy_vggt_size": round(sum(p == g for p, g in before_pairs) / max(len(before_pairs), 1), 4),
        "accuracy_final_size": round(sum(p == g for p, g in after_pairs) / max(len(after_pairs), 1), 4),
        "records": rows,
    }


def audit_color_errors(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    match_dist_px: float = _MATCH_DIST_PX,
) -> dict:
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    errors: List[dict] = []
    all_pairs: List[Tuple[str, str]] = []
    err_by_size: Counter = Counter()
    err_occluded: Counter = Counter()
    err_small_mask: Counter = Counter()

    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        paths = _folder_paths(folder)
        if not paths["scene_graph"].is_file():
            continue
        sg = json.loads(paths["scene_graph"].read_text(encoding="utf-8"))
        idx = by_image[image_fn][0]["image_index"]
        gt_objects = scenes_by_index[idx]["objects"]
        pred_nodes = _pred_centroids(sg)
        gt_nodes = _gt_centroids(gt_objects)
        pairs = _match_pairs(
            [(a, b, c, n) for a, b, c, n in pred_nodes],
            [(i, x, y, o) for i, x, y, o in gt_nodes],
            max_dist=match_dist_px,
        )
        masks = {m["id"]: m for m in (_read_json(paths["masks"]) or {}).get("masks", [])}

        for pnode, gobj in pairs:
            gt_c = str(gobj.get("color", "unknown")).lower()
            pred_c = _node_attr(pnode, "color")
            conf = float(pnode.get("color_confidence", pnode.get("confidence", {}).get("color", 0)))
            mask_area = int(masks.get(pnode["id"], {}).get("area", 0))
            all_pairs.append((pred_c, gt_c))
            if pred_c == gt_c:
                continue
            is_small = str(gobj.get("size", "")).lower() == "small" or mask_area < 800
            occluded = float(pnode.get("visibility", 1.0)) < 0.85 or pnode.get("heavily_occluded")
            errors.append({
                "image": image_fn,
                "object_id": pnode["id"],
                "GT_color": gt_c,
                "pred_color": pred_c,
                "confidence": round(conf, 4),
                "mask_area": mask_area,
                "gt_size": gobj.get("size"),
                "visibility": pnode.get("visibility"),
                "heavily_occluded": bool(pnode.get("heavily_occluded")),
            })
            err_by_size["small" if is_small else "large"] += 1
            err_occluded["occluded" if occluded else "visible"] += 1
            if mask_area < 800:
                err_small_mask["small_mask"] += 1

    top_modes = Counter(f"{e['GT_color']}->{e['pred_color']}" for e in errors).most_common(10)
    return {
        "matched_objects": len(all_pairs),
        "color_accuracy": round(sum(p == g for p, g in all_pairs) / max(len(all_pairs), 1), 4),
        "confusion_matrix": _confusion_matrix(all_pairs),
        "num_errors": len(errors),
        "errors": errors,
        "failure_correlations": {
            "by_gt_size": dict(err_by_size),
            "by_occlusion": dict(err_occluded),
            "by_small_mask_area_lt_800": dict(err_small_mask),
        },
        "top_failure_modes": [{"pattern": k, "count": v} for k, v in top_modes],
    }


def audit_node_recall_detailed(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    match_dist_px: float = _MATCH_DIST_PX,
    worst_k: int = 50,
) -> dict:
    from graphspar3d.benchmark.node_recall import compute_node_recall

    base = compute_node_recall(eval_dir, dataset, split, cfg, match_dist_px=match_dist_px)
    per_image = []
    for row in base.get("per_image", []):
        idx = row["image_index"]
        matched_gt = {m["gt_index"] for m in row.get("matches", [])}
        matched_pred = {m["pred_id"] for m in row.get("matches", [])}
        folder = eval_dir / image_folder_name(row["image_filename"])
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        sg = json.loads(sg_path.read_text(encoding="utf-8")) if sg_path.is_file() else {"nodes": []}
        all_pred_ids = [n["id"] for n in sg.get("nodes", [])]
        _, _, scenes_path = resolve_paths(dataset, split, cfg)
        scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
        gt_objs = scenes[idx]["objects"]
        missing = [i for i in range(len(gt_objs)) if i not in matched_gt]
        extra = [pid for pid in all_pred_ids if pid not in matched_pred]
        enriched = {
            **row,
            "missing_gt_indices": missing,
            "extra_pred_ids": extra,
            "missing_objects": [
                {"gt_index": i, "label": f"{gt_objs[i]['size']} {gt_objs[i]['color']} {gt_objs[i]['shape']}"}
                for i in missing
            ],
            "extra_objects": [
                {"pred_id": pid, "label": next((n.get("label") for n in sg["nodes"] if n["id"] == pid), "")}
                for pid in extra
            ],
        }
        per_image.append(enriched)

    under = [r for r in per_image if r["pred_nodes"] < r["gt_objects"]]
    under.sort(key=lambda r: (r["gt_objects"] - r["pred_nodes"], r["false_negatives"]), reverse=True)
    return {
        **{k: v for k, v in base.items() if k != "per_image"},
        "per_image": per_image,
        "under_detected_scenes": len(under),
        "worst_under_detection_top50": under[:worst_k],
    }


def audit_duplicates(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
) -> dict:
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    scenes_with_dupes: List[dict] = []
    seg_dupes = 0
    clevr_dupes = 0

    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        paths = _folder_paths(folder)
        if not paths["scene_graph"].is_file():
            continue
        sg = json.loads(paths["scene_graph"].read_text(encoding="utf-8"))
        idx = by_image[image_fn][0]["image_index"]
        gt_objs = scenes_by_index[idx]["objects"]
        gt_cs = Counter((o["color"], o["shape"]) for o in gt_objs)

        nodes = sg.get("nodes", [])
        by_label: Dict[str, List[dict]] = defaultdict(list)
        for n in nodes:
            key = f"{n.get('color','?')} {n.get('shape','?')}"
            by_label[key].append(n)

        scene_dupes = []
        for label, group in by_label.items():
            if len(group) < 2:
                continue
            gt_count = gt_cs.get(tuple(label.split()), 0)
            kind = "clevr_duplicate" if gt_count >= 2 else "segmentation_duplicate"
            if kind == "segmentation_duplicate":
                seg_dupes += 1
            else:
                clevr_dupes += 1
            scene_dupes.append({
                "label": label,
                "count": len(group),
                "gt_expected_count": gt_count,
                "kind": kind,
                "object_ids": [n["id"] for n in group],
            })
        if scene_dupes:
            dedup_report = _read_json(paths["dedup"]) or {}
            scenes_with_dupes.append({
                "image_filename": image_fn,
                "image_index": idx,
                "duplicate_groups": scene_dupes,
                "dedup_removed": dedup_report.get("removed_duplicates", []),
            })

    return {
        "scenes_with_duplicate_labels": len(scenes_with_dupes),
        "segmentation_duplicate_groups": seg_dupes,
        "clevr_legitimate_duplicate_groups": clevr_dupes,
        "scenes": scenes_with_dupes,
    }


def _load_timestamps_from_memory_report(path: Path) -> dict:
    data = _read_json(path)
    if not isinstance(data, dict):
        return {}
    events = data.get("events", [])
    loads: Dict[str, float] = {}
    last_ts: Optional[str] = None
    for ev in events:
        stage = ev.get("stage", "")
        ts = ev.get("timestamp", "")
        if stage.startswith("before_load_"):
            model = stage.replace("before_load_", "")
            last_ts = ts
            loads[f"{model}_load_start"] = ts
        elif stage.startswith("after_load_") and last_ts:
            model = stage.replace("after_load_", "")
            loads[f"{model}_loaded"] = ts
    return loads


def audit_runtime(
    tmp_base: Path,
    *,
    max_runs: int = 200,
) -> dict:
    runs = sorted(tmp_base.glob("run_*/run_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    runs = runs[:max_runs]
    records: List[dict] = []
    vggt_times: List[float] = []
    mask_counts: List[int] = []

    for summary_path in runs:
        summary = _read_json(summary_path)
        if not isinstance(summary, dict):
            continue
        stages = summary.get("stages", {})
        runtime = summary.get("runtime", {}).get("stage_times_s", {})
        image = Path(summary.get("image", "")).name
        mem_path = summary_path.parent / "memory_report.json"
        mem = _read_json(mem_path) if mem_path.is_file() else {}

        masks_n = stages.get("01_masks", {}).get("num_masks", 0)
        mask_counts.append(int(masks_n))
        vggt_s = float(runtime.get("03_vggt_early", stages.get("03_vggt_early", {}).get("time_s", 0)))
        vggt_times.append(vggt_s)

        records.append({
            "run_dir": summary_path.parent.name,
            "image": image,
            "total_s": summary.get("runtime", {}).get("total_s"),
            "sam2_masks_s": runtime.get("01_masks"),
            "vggt_early_s": vggt_s,
            "dinov2_attributes_s": runtime.get("02_attributes"),
            "geometry_lift_s": runtime.get("03_geometry"),
            "scene_graph_s": runtime.get("05_scene_graph"),
            "num_masks": masks_n,
            "peak_vram_mb": mem.get("peak_vram_mb") if isinstance(mem, dict) else None,
            "peak_ram_gb": mem.get("peak_ram_gb") if isinstance(mem, dict) else None,
        })

    def _stats(vals: List[float]) -> dict:
        if not vals:
            return {}
        return {
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "mean": round(statistics.mean(vals), 2),
            "median": round(statistics.median(vals), 2),
            "p95": round(float(np.percentile(vals, 95)), 2) if len(vals) >= 5 else None,
        }

    return {
        "runs_analyzed": len(records),
        "stage_time_stats": {
            "total_s": _stats([float(r["total_s"]) for r in records if r.get("total_s")]),
            "sam2_masks_s": _stats([float(r["sam2_masks_s"]) for r in records if r.get("sam2_masks_s")]),
            "vggt_early_s": _stats(vggt_times),
            "dinov2_attributes_s": _stats([float(r["dinov2_attributes_s"]) for r in records if r.get("dinov2_attributes_s")]),
        },
        "vggt_variance_hypothesis": {
            "note": (
                "run_summary stage time includes model LOAD + inference + save + unload each image. "
                "VGGT load reads ~4.7GB safetensors from disk (~6s). Variance also correlates with "
                "RAM pressure, mask count (depth split re-runs), and Windows swap."
            ),
            "vggt_s_vs_mask_count_correlation": (
                round(float(np.corrcoef(vggt_times, mask_counts)[0, 1]), 3)
                if len(vggt_times) >= 3 and len(mask_counts) >= 3 else None
            ),
        },
        "records": records,
    }


def write_color_errors_csv(errors: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "object_id", "GT_color", "pred_color", "confidence", "mask_area"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in errors:
            w.writerow({k: row.get(k) for k in fields})


def build_fix_plan(
    size_audit: dict,
    color_audit: dict,
    recall_audit: dict,
    dup_audit: dict,
    runtime_audit: dict,
) -> str:
    lines = [
        "# Perception Fix Plan",
        "",
        "## 1. Small-object root cause",
        "",
        f"- Matched objects audited: **{size_audit.get('matched_objects', 0)}**",
        f"- GT size mix: `{size_audit.get('gt_size_distribution', {})}`",
        f"- Pred size mix: `{size_audit.get('pred_size_distribution', {})}`",
        f"- VGGT size accuracy (before scene-graph correction): **{size_audit.get('accuracy_vggt_size', 'n/a')}**",
        f"- Final size accuracy (after `_infer_lateral_size`): **{size_audit.get('accuracy_final_size', 'n/a')}**",
        f"- Large-object bias: `{size_audit.get('large_object_bias', {})}`",
        "",
        "**Code paths:**",
        "- `perception/size_score.py` — `estimate_size_from_3d_extent`, hybrid threshold",
        "- `perception/apply.py` — VGGT lateral metric → `size_eval.json`",
        "- `graph/scene_graph_builder.py` — `_infer_lateral_size` (2-of-3 vote: bbox, lateral, mask area)",
        "- `models/attribute_classifier.py` — Stage02 bbox-only size (pre-VGGT)",
        "",
        "**Likely cause:** hybrid/threshold sizing + `_infer_lateral_size` 2-of-3 voting pushes borderline objects to **large**; single-object scenes cannot split small/large clusters.",
        "",
        "## 2. Color-error root cause",
        "",
        f"- Color accuracy: **{color_audit.get('color_accuracy', 'n/a')}**",
        f"- Top failure modes: `{color_audit.get('top_failure_modes', [])[:5]}`",
        f"- Error correlations: `{color_audit.get('failure_correlations', {})}`",
        "",
        "**Likely cause:** HSV fallback (`graph/scene_graph_builder.classify_color`) when DINO color checkpoint missing; errors concentrate on small/occluded objects.",
        "",
        "## 3. Missing-object root cause",
        "",
        f"- Under-detected scenes: **{recall_audit.get('under_detected_scenes', 0)}** / {recall_audit.get('num_images', 0)}",
        f"- Aggregate recall: `{recall_audit.get('aggregate', {}).get('object_recall')}`",
        "",
        "**Likely cause:** SAM2 shadow/background filters + missed second-pass recovery for small/chromatic objects.",
        "",
        "## 4. Duplicate-object root cause",
        "",
        f"- Scenes with duplicate labels: **{dup_audit.get('scenes_with_duplicate_labels', 0)}**",
        f"- Segmentation duplicates: **{dup_audit.get('segmentation_duplicate_groups', 0)}**",
        f"- Legitimate CLEVR duplicates: **{dup_audit.get('clevr_legitimate_duplicate_groups', 0)}**",
        "",
        "## 5. Runtime bottleneck root cause",
        "",
        f"- Runs analyzed: **{runtime_audit.get('runs_analyzed', 0)}**",
        f"- Stage stats: `{json.dumps(runtime_audit.get('stage_time_stats', {}), indent=2)}`",
        "",
        "**Dominant cost:** per-image **VGGT load (~6s) + SAM2 load (~1.4s) + DINO load (~2s)** — models reload every image.",
        f"- VGGT stage time stats: `{runtime_audit.get('stage_time_stats', {}).get('vggt_early_s', {})}`",
        "",
        "## Ranked fixes (expected accuracy gain)",
        "",
        "| Priority | Fix | Expected gain | Safe before submission? | Retrain? |",
        "|----------|-----|---------------|----------------|----------|",
        "| 1 | Cache SAM2/VGGT/DINO across eval images | Runtime −50–60% (not accuracy) | Yes | No |",
        "| 2 | Calibrate `size_boundary` / fix small-object threshold (`size_score.py`, `_infer_lateral_size`) | Size +3–8% spatial | Yes | No |",
        "| 3 | Train/use DINO color checkpoint (remove HSV fallback) | Color +5–12% | Yes | Yes (color head) |",
        "| 4 | SAM2 second-pass tuning for small objects | Recall +2–5% | Yes | No |",
        "| 5 | Dedup IoU threshold tuning | Duplicates −1–3% FP | Yes | No |",
        "| 6 | Remove material (done — not in benchmark) | No accuracy change | Yes | No |",
        "",
    ]
    return "\n".join(lines)


def write_runtime_bottlenecks_md(runtime_audit: dict, path: Path) -> None:
    stats = runtime_audit.get("stage_time_stats", {})
    lines = [
        "# Runtime Bottlenecks",
        "",
        "## Per-image stage times (from `run_summary.json`)",
        "",
        "Note: `03_vggt_early` includes **load + inference + save + unload**, not inference alone.",
        "",
        f"| Stage | min | median | mean | max | p95 |",
        f"|-------|-----|--------|------|-----|-----|",
    ]
    for stage, s in stats.items():
        if not s:
            continue
        lines.append(
            f"| {stage} | {s.get('min','')} | {s.get('median','')} | {s.get('mean','')} | {s.get('max','')} | {s.get('p95','')} |"
        )
    lines.extend([
        "",
        "## Why VGGT varies (1s vs 22s vs 130s)",
        "",
        "1. **Cold model load every image** — reads 4.7GB weights from disk (~6s).",
        "2. **RAM pressure** — repeated load/unload causes paging (peak RAM 15–24GB in logs).",
        "3. **Mask count** — more masks → longer SAM2 → longer depth-split → delayed VGGT start under memory contention.",
        "4. **No model caching in batch eval** — each image is a fresh `run_pipeline()` call.",
        "",
        f"VGGT vs mask count correlation: {runtime_audit.get('vggt_variance_hypothesis', {}).get('vggt_s_vs_mask_count_correlation')}",
        "",
        "## Recommended fix",
        "",
        "Add **model session cache** in eval loop (keep SAM2/VGGT/DINO loaded between images).",
        "Expected: ~17s → ~8–10s per image without changing outputs.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
