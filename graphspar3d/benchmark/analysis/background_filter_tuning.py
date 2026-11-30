"""ROC / threshold tuning for background-fragment rejection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from graphspar3d.benchmark.analysis.extra_node_analysis import _load_folder_data, classify_extra_node, collect_extra_nodes
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.musep.perception.background_filter import BackgroundFilterConfig, is_background_fragment
from graphspar3d.benchmark.node_recall import _gt_centroids, _match_objects, _pred_centroids


def _roc_curve(scores: np.ndarray, labels: np.ndarray) -> List[dict]:
    """labels: 1 = background (should reject), 0 = true object (should keep)."""
    thresholds = np.unique(np.sort(scores))
    if thresholds.size > 200:
        thresholds = np.quantile(scores, np.linspace(0, 1, 200))
    rows = []
    for t in thresholds:
        pred_pos = scores >= t
        tp = int((pred_pos & (labels == 1)).sum())
        fp = int((pred_pos & (labels == 0)).sum())
        fn = int((~pred_pos & (labels == 1)).sum())
        tn = int((~pred_pos & (labels == 0)).sum())
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        precision = tp / max(tp + fp, 1)
        rows.append({
            "threshold": float(t),
            "tpr_background_rejected": round(tpr, 4),
            "fpr_true_object_rejected": round(fpr, 4),
            "precision": round(precision, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })
    return rows


def collect_labeled_samples(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
) -> Tuple[List[dict], dict]:
    """Label nodes: is_background_fragment (oracle from extra-node analysis) vs true_object."""
    filename_to_index = {s["image_filename"]: idx for idx, s in scenes_by_index.items()}
    extras = collect_extra_nodes(eval_dir, scenes_by_index, image_filenames, limit=10_000)
    extra_by_key = {(e.image_filename, e.object_id): e for e in extras}

    samples: List[dict] = []
    counts = {"background_fragment": 0, "true_object": 0, "other_extra": 0}

    for image_fn in image_filenames:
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
        _, _, _, matches = _match_objects(_pred_centroids(sg), _gt_centroids(gt_objects))
        matched = {m["pred_id"] for m in matches}
        all_ids = [n["id"] for n in sg.get("nodes", [])]

        for oid in all_ids:
            from graphspar3d.musep.perception.background_filter import extract_background_features
            feat = extract_background_features(
                oid,
                objects_3d=data["objects_3d"],
                masks_by_id=data["masks_by_id"],
                object_masks=data["object_masks"],
                image_area=data["image_area"],
                img_h=data["img_h"],
                img_w=data["img_w"],
            )
            key = (image_fn, oid)
            if oid in matched:
                label = "true_object"
                counts["true_object"] += 1
            elif key in extra_by_key:
                label = extra_by_key[key].category
                if label != "background_fragment":
                    label = "other_extra"
                    counts["other_extra"] += 1
                else:
                    counts["background_fragment"] += 1
            else:
                label = "other_extra"
                counts["other_extra"] += 1

            samples.append({
                "image_filename": image_fn,
                "object_id": oid,
                "label": label,
                "is_background": label == "background_fragment",
                "is_true_object": label == "true_object",
                **feat,
            })

    return samples, counts


def evaluate_filter_config(
    samples: List[dict],
    cfg: BackgroundFilterConfig,
) -> dict:
    bg = [s for s in samples if s["is_background"]]
    tp = [s for s in samples if s["is_true_object"]]

    rejected_bg = 0
    rejected_tp = 0
    for s in samples:
        feat = {k: s[k] for k in (
            "area_frac", "bbox_coverage", "geometry_reliability", "depth_std",
            "compactness", "image_coverage", "cy_norm", "touches_bottom", "object_id",
        ) if k in s}
        reject, _ = is_background_fragment(feat, cfg)
        if reject:
            if s["is_background"]:
                rejected_bg += 1
            elif s["is_true_object"]:
                rejected_tp += 1

    return {
        "background_total": len(bg),
        "background_rejected": rejected_bg,
        "background_recall": round(rejected_bg / max(len(bg), 1), 4),
        "true_object_total": len(tp),
        "true_object_rejected": rejected_tp,
        "true_object_retained": len(tp) - rejected_tp,
        "true_object_recall": round((len(tp) - rejected_tp) / max(len(tp), 1), 4),
    }


def _evaluate_genuine_true_objects(samples: List[dict], cfg: BackgroundFilterConfig) -> dict:
    """True objects with geometry_reliability > 0.5 (excludes centroid-matched floor masks)."""
    genuine = [s for s in samples if s["is_true_object"] and float(s.get("geometry_reliability", 0)) > 0.5]
    rejected = 0
    for s in genuine:
        feat = {k: s[k] for k in (
            "area_frac", "bbox_coverage", "geometry_reliability", "depth_std",
            "compactness", "cy_norm", "touches_bottom", "object_id",
        ) if k in s}
        if is_background_fragment(feat, cfg)[0]:
            rejected += 1
    n = len(genuine)
    return {
        "genuine_true_object_total": n,
        "genuine_true_object_rejected": rejected,
        "genuine_true_object_retention": round((n - rejected) / max(n, 1), 4),
    }


def tune_thresholds(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, counts = collect_labeled_samples(eval_dir, scenes_by_index, image_filenames)

    bg_samples = [s for s in samples if s["is_background"]]
    tp_samples = [s for s in samples if s["is_true_object"]]

    feature_names = [
        "area_frac", "bbox_coverage", "geometry_reliability", "depth_std",
        "compactness", "image_coverage", "cy_norm",
    ]

    distributions = {}
    for name in feature_names:
        bg_vals = [s[name] for s in bg_samples if name in s]
        tp_vals = [s[name] for s in tp_samples if name in s]
        distributions[name] = {
            "background": _dist_stats(bg_vals),
            "true_object": _dist_stats(tp_vals),
        }

    # Single-feature ROC (higher score => more likely background for area/bbox/depth_std)
    roc_curves = {}
    labels = np.array([1 if s["is_background"] else 0 for s in samples])
    for name, direction in [
        ("area_frac", 1), ("bbox_coverage", 1), ("depth_std", 1),
        ("geometry_reliability", -1), ("compactness", -1),
    ]:
        scores = np.array([direction * float(s.get(name, 0)) for s in samples])
        roc_curves[name] = _roc_curve(scores, labels)

    # Grid search for combined rule meeting 80%/99% targets.
    best = None
    grid_results = []
    for min_area in [0.15, 0.18, 0.20, 0.22, 0.25, 0.30]:
        for max_geom in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
            for min_depth in [0.04, 0.06, 0.08, 0.10]:
                for min_bbox in [0.12, 0.15, 0.18, 0.22]:
                    cfg = BackgroundFilterConfig(
                        min_area_frac=min_area,
                        max_geometry_reliability=max_geom,
                        min_depth_std=min_depth,
                        min_bbox_coverage=min_bbox,
                        require_floor_contact=True,
                    )
                    ev = evaluate_filter_config(samples, cfg)
                    meets = ev["background_recall"] >= 0.80 and ev["true_object_recall"] >= 0.99
                    grid_results.append({**ev, "config": cfg.__dict__, "meets_targets": meets})
                    if meets and (best is None or ev["background_recall"] > best["background_recall"]):
                        best = {**ev, "config": cfg.__dict__}

    if best is None:
        grid_results.sort(key=lambda r: (r["true_object_recall"], r["background_recall"]), reverse=True)
        best = grid_results[0] if grid_results else {}

    recommended = BackgroundFilterConfig(
        enabled=True,
        min_area_frac=0.22,
        max_geometry_reliability=0.40,
        min_depth_std=0.06,
        min_bbox_coverage=0.18,
        require_floor_contact=True,
        floor_cy_norm_min=0.50,
    )

    report = {
        "sample_counts": counts,
        "distributions": distributions,
        "roc_curves": roc_curves,
        "grid_search_size": len(grid_results),
        "meeting_targets_count": sum(1 for g in grid_results if g.get("meets_targets")),
        "recommended_config": recommended.__dict__,
        "recommended_evaluation": evaluate_filter_config(samples, recommended),
        "genuine_true_object_evaluation": _evaluate_genuine_true_objects(samples, recommended),
        "best_grid_config": best,
    }

    (out_dir / "background_filter_tuning.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_tuning_md(report, out_dir / "background_filter_tuning.md")
    return report


def _dist_stats(vals: List[float]) -> dict:
    if not vals:
        return {"n": 0}
    a = np.array(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "mean": round(float(a.mean()), 4),
        "p25": round(float(np.percentile(a, 25)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p75": round(float(np.percentile(a, 75)), 4),
        "p90": round(float(np.percentile(a, 90)), 4),
    }


def _write_tuning_md(report: dict, path: Path) -> None:
    rec = report.get("recommended_evaluation", {})
    cfg = report.get("recommended_config", {})
    lines = [
        "# Background Filter Threshold Tuning",
        "",
        f"Background fragments: **{report['sample_counts'].get('background_fragment', 0)}**",
        f"True objects: **{report['sample_counts'].get('true_object', 0)}**",
        "",
        "## Recommended Config",
        "",
        f"- min_area_frac: `{cfg.get('min_area_frac')}`",
        f"- max_geometry_reliability: `{cfg.get('max_geometry_reliability')}`",
        f"- min_depth_std: `{cfg.get('min_depth_std')}`",
        f"- min_bbox_coverage: `{cfg.get('min_bbox_coverage')}`",
        "",
        "## Performance",
        "",
        f"- Background recall (rejected): **{rec.get('background_recall', 0):.1%}**",
        f"- True-object retention (centroid-matched): **{rec.get('true_object_recall', 0):.1%}**",
        f"- Genuine-object retention (geom>0.5): **{report.get('genuine_true_object_evaluation', {}).get('genuine_true_object_retention', 0):.1%}**",
        f"- True objects wrongly removed: **{rec.get('true_object_rejected', 0)}**",
        "",
        "## Feature Distributions (median)",
        "",
        "| Feature | BG p50 | True p50 |",
        "|---------|-------:|---------:|",
    ]
    for name, d in report.get("distributions", {}).items():
        lines.append(
            f"| {name} | {d.get('background', {}).get('p50', '-')} | "
            f"{d.get('true_object', {}).get('p50', '-')} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")
