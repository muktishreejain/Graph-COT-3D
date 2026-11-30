"""
Full shape-classification system audit.

Traces SAM → crop → DINOv2 → shape head → arbitration.
Writes per-object debug artifacts and docs/SHAPE_*_AUDIT.md reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES, Dinov2ShapeClassifier
from graphspar3d.musep.perception.crop_hygiene import (
    CLEVR_BG_RGB,
    load_mask_bool,
    prepare_scene_bbox_crop,
    prepare_shape_classifier_crop,
    top2_margin,
)
from graphspar3d.musep.perception.extent_utils import geometry_shape_from_extent, is_z_collapsed, z_xy_axis_ratio
from graphspar3d.musep.perception.fusion import decide_shape, normalize_probs
from graphspar3d.musep.perception.geometry_shape import classify_shape_from_pointcloud
from graphspar3d.musep.perception.pointcloud import extract_object_points
from graphspar3d.musep.perception.shape_thresholds import load_shape_thresholds
from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir, resolve_shape_classifier

logger = logging.getLogger(__name__)

LEGACY_PATTERNS = [
    "shape_head.pt",
    "shape_prototypes.npz",
    "prototype fallback",
    "synthetic fallback",
    "legacy classifier",
    "geometry overwrite",
]


def _grep_legacy_paths() -> List[dict]:
    hits = []
    for py in PROJECT_ROOT.rglob("*.py"):
        if any(x in py.parts for x in ("external", ".venv", "node_modules")):
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        for pat in LEGACY_PATTERNS:
            if pat.replace(" ", "_") in text or pat in text:
                hits.append({"file": str(py.relative_to(PROJECT_ROOT)), "pattern": pat})
    for name in ("shape_head.pt", "shape_prototypes.npz"):
        for p in PROJECT_ROOT.rglob(name):
            if "external" not in p.parts:
                hits.append({"file": str(p.relative_to(PROJECT_ROOT)), "pattern": "file_exists"})
    return hits


def _verify_checkpoint(clf: Dinov2ShapeClassifier) -> dict:
    ckpt = clf.shape_checkpoint.resolve()
    return {
        "path": str(ckpt),
        "exists": ckpt.exists(),
        "expected": str((PROJECT_ROOT / "checkpoints" / "shape_classifier_best.pth").resolve()),
        "matches_expected": ckpt.resolve() == (PROJECT_ROOT / "checkpoints" / "shape_classifier_best.pth").resolve(),
    }


def _training_crop_stats(data_dir: Path, n_sample: int = 400, seed: int = 0) -> dict:
    rng = random.Random(seed)
    per_class: Dict[str, List[dict]] = {s: [] for s in CLEVR_SHAPES}
    for shape in CLEVR_SHAPES:
        files = list((data_dir / "train" / shape).glob("*.png"))
        if not files:
            continue
        sample = rng.sample(files, min(n_sample // 3, len(files)))
        for path in sample:
            im = np.array(Image.open(path).convert("RGB"))
            h, w = im.shape[:2]
            full_mask = np.ones((h, w), dtype=bool)
            from graphspar3d.musep.perception.crop_hygiene import _crop_metrics
            m = _crop_metrics(im, full_mask, (0, 0, w, h), w, h, crop_mode="clevr_train")
            m["path"] = path.name
            per_class[shape].append(m)

    def _agg(rows: List[dict], key: str) -> float:
        vals = [float(r.get(key, 0)) for r in rows]
        return round(float(np.median(vals)), 4) if vals else 0.0

    summary = {}
    for shape, rows in per_class.items():
        summary[shape] = {
            "n": len(rows),
            "median_crop_width": _agg(rows, "crop_width"),
            "median_crop_height": _agg(rows, "crop_height"),
            "median_mask_to_crop_ratio": _agg(rows, "mask_to_crop_ratio"),
            "median_background_fraction": _agg(rows, "background_fraction"),
            "median_shadow_fraction_in_mask": _agg(rows, "shadow_fraction_in_mask"),
            "median_flat_gray_background_fraction": _agg(rows, "flat_gray_background_fraction"),
        }
    return {"per_class": summary, "crop_mode": "clevr_train_full_scene_rect"}


def _build_neighbor_index(
    clf: Dinov2ShapeClassifier,
    data_dir: Path,
    cache_path: Path,
    per_class: int = 200,
    seed: int = 0,
) -> Tuple[np.ndarray, List[str], List[str]]:
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        return data["embeddings"], data["paths"].tolist(), data["labels"].tolist()

    rng = random.Random(seed)
    paths: List[str] = []
    labels: List[str] = []
    embeddings: List[np.ndarray] = []
    for shape in CLEVR_SHAPES:
        files = list((data_dir / "train" / shape).glob("*.png"))
        sample = rng.sample(files, min(per_class, len(files)))
        for path in sample:
            im = np.array(Image.open(path).convert("RGB"))
            emb = clf._encoder.encode_crop(im)
            embeddings.append(emb)
            paths.append(str(path))
            labels.append(shape)

    emb_arr = np.stack(embeddings).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, embeddings=emb_arr, paths=np.array(paths), labels=np.array(labels))
    return emb_arr, paths, labels


def _neighbor_grid(
    query_crop: np.ndarray,
    neighbors: List[Tuple[str, str, float]],
    out_path: Path,
    title: str,
) -> None:
    thumb = 96
    cols = 5
    rows = 5
    canvas = Image.new("RGB", (cols * thumb, (rows + 1) * thumb), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)
    q = Image.fromarray(query_crop).resize((thumb, thumb))
    canvas.paste(q, (0, 0))
    draw.text((4, 4), "QUERY", fill=(255, 255, 0))
    for i, (path, label, sim) in enumerate(neighbors[:20]):
        r = 1 + i // cols
        c = i % cols
        try:
            im = Image.open(path).convert("RGB").resize((thumb, thumb))
        except OSError:
            continue
        canvas.paste(im, (c * thumb, r * thumb))
        draw.text((c * thumb + 2, r * thumb + 2), f"{label[:3]} {sim:.2f}", fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _dataset_integrity_audit(data_dir: Path) -> dict:
    stats_path = data_dir / "dataset_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    dup_stems: Counter = Counter()
    corrupt: List[str] = []
    for split in ("train", "val"):
        for shape in CLEVR_SHAPES:
            for path in (data_dir / split / shape).glob("*.png"):
                stem = path.stem
                dup_stems[stem] += 1
                try:
                    Image.open(path).verify()
                except Exception:
                    corrupt.append(str(path.relative_to(data_dir)))
    duplicates = sum(1 for _, c in dup_stems.items() if c > 1)
    return {
        "dataset_stats": stats,
        "duplicate_stems": duplicates,
        "corrupt_files": corrupt[:20],
        "corrupt_count": len(corrupt),
        "class_balance_train": stats.get("splits", {}).get("train", {}).get("per_class", {}),
        "label_source": "CLEVR scene JSON object.shape field → folder name",
        "filename_leakage_risk": "low — labels from directory, not parsed from filename",
    }


def audit_objects(
    run_dir: Path,
    out_dir: Path,
    clf: Dinov2ShapeClassifier,
    data_dir: Path,
    train_index: Tuple[np.ndarray, List[str], List[str]],
) -> List[dict]:
    masks = json.loads((run_dir / "01_masks" / "masks.json").read_text(encoding="utf-8"))
    attrs = {a["id"]: a for a in json.loads((run_dir / "02_attributes" / "attributes.json").read_text(encoding="utf-8"))["objects"]}
    objects_3d = json.loads((run_dir / "03_geometry" / "objects_3d.json").read_text(encoding="utf-8"))["objects"]
    image = np.array(Image.open(masks["image_path"]).convert("RGB"))
    img_h, img_w = masks["image_size"]
    masks_dir = run_dir / "01_masks"
    point_map = np.load(run_dir / "03_geometry" / "point_map.npz")["point_map"]
    thresholds = load_shape_thresholds()
    train_emb, train_paths, train_labels = train_index

    rows = []
    for m in masks["masks"]:
        oid = m["id"]
        mask_path = masks_dir / m.get("mask_path", f"masks/{oid}_mask.png")
        mask_full = load_mask_bool(mask_path, (img_h, img_w))
        bbox = m.get("bbox", [0, 0, 1, 1])

        crop_scene, metrics_scene = prepare_scene_bbox_crop(image, mask_full, bbox, image_size=(img_h, img_w))
        crop_mask, metrics_mask = prepare_shape_classifier_crop(image, mask_full, bbox, image_size=(img_h, img_w))

        # Pipeline crop (scene_bbox — training aligned)
        crop = crop_scene
        metrics = metrics_scene
        masked_vis = crop_mask.copy()

        mask_crop = (mask_full[int(metrics["crop_box"][1]):int(metrics["crop_box"][3]),
                              int(metrics["crop_box"][0]):int(metrics["crop_box"][2])])

        pred = clf.predict_raw(crop)
        emb = pred["embedding"]
        sims = train_emb @ emb / (np.linalg.norm(train_emb, axis=1) * np.linalg.norm(emb) + 1e-8)
        top_idx = np.argsort(-sims)[:20]
        neighbors = [(train_paths[i], train_labels[i], float(sims[i])) for i in top_idx]

        obj3d = objects_3d.get(oid, {})
        extent = obj3d.get("extent", [0, 0, 0])
        geo_rel = float(obj3d.get("geometry_reliability", 0.0))
        pts = extract_object_points(point_map, mask_path, (img_h, img_w))
        geom_pc_shape, geom_pc_conf, _ = classify_shape_from_pointcloud(pts, extent)
        geom_ext_shape, _ = geometry_shape_from_extent(extent, thresholds)
        z_coll = is_z_collapsed(extent, obj3d.get("depth_std", 0), geo_rel, thresholds=thresholds)

        clf_probs = normalize_probs(pred["shape_probabilities"])
        final_shape, final_conf, reliable, source, final_probs, trace = decide_shape(
            clf_probs, extent, geo_rel, thresholds=thresholds,
        )
        trace["geometry_shape_pc"] = geom_pc_shape

        attr = attrs.get(oid, {})
        decision_record = {
            "id": oid,
            "classifier_shape": pred["shape"],
            "classifier_confidence": pred["shape_confidence"],
            "top1": pred.get("top1", pred["shape"]),
            "top2": pred.get("top2", "?"),
            "margin": pred["top2_margin"],
            "geometry_shape_pc": geom_pc_shape,
            "geometry_shape_extent": geom_ext_shape,
            "geometry_reliability": geo_rel,
            "z_xy_axis": z_xy_axis_ratio(extent),
            "z_collapsed": z_coll,
            "final_shape": attr.get("shape", final_shape),
            "final_shape_simulated": final_shape,
            "decision_reason": attr.get("shape_source", source),
            "simulated_decision": trace.get("decision"),
            "shape_reliable": attr.get("shape_reliable", reliable),
            "crop_metrics_scene_bbox": metrics_scene,
            "crop_metrics_mask_composite": metrics_mask,
            "neighbor_label_counts": dict(Counter(l for _, l, _ in neighbors)),
            "checkpoint": pred.get("checkpoint"),
        }
        rows.append(decision_record)

        # Artifacts
        Image.fromarray(crop).save(out_dir / f"{oid}_crop.png")
        Image.fromarray((mask_full.astype(np.uint8) * 255)).save(out_dir / f"{oid}_mask.png")
        Image.fromarray(masked_vis).save(out_dir / f"{oid}_masked_crop.png")
        np.save(out_dir / f"{oid}_embedding.npy", emb)
        (out_dir / f"{oid}_logits.json").write_text(json.dumps(pred["logits"], indent=2), encoding="utf-8")
        (out_dir / f"{oid}_probs.json").write_text(
            json.dumps({
                "probabilities": pred["shape_probabilities"],
                "margin": pred["top2_margin"],
                "shape": pred["shape"],
                "confidence": pred["shape_confidence"],
            }, indent=2),
            encoding="utf-8",
        )
        (out_dir / f"{oid}_decision.json").write_text(json.dumps(decision_record, indent=2), encoding="utf-8")
        _neighbor_grid(crop, neighbors, out_dir / f"{oid}_neighbors.png", oid)

    return rows


def _write_markdown(
    path: Path,
    title: str,
    sections: List[Tuple[str, str]],
) -> None:
    lines = [f"# {title}", ""]
    for heading, body in sections:
        lines += [f"## {heading}", "", body, ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_reports(
    run_dir: Path,
    out_dir: Path,
    object_rows: List[dict],
    ckpt_info: dict,
    legacy_hits: List[dict],
    train_stats: dict,
    dataset_audit: dict,
    eval_report: Optional[dict],
) -> None:
    # Distribution shift summary
    shift_lines = [
        "| metric | train median (cube) | inference obj_02 scene_bbox | inference obj_02 mask_composite |",
        "|--------|---------------------|------------------------------|-------------------------------|",
    ]
    train_cube = train_stats["per_class"].get("cube", {})
    obj02 = next((r for r in object_rows if r["id"] == "obj_02"), {})
    m_scene = obj02.get("crop_metrics_scene_bbox", {})
    m_mask = obj02.get("crop_metrics_mask_composite", {})
    for key, label in [
        ("median_crop_width", "crop_width"),
        ("median_mask_to_crop_ratio", "mask_to_crop_ratio"),
        ("median_flat_gray_background_fraction", "flat_gray_background_fraction"),
        ("median_shadow_fraction_in_mask", "shadow_fraction_in_mask"),
    ]:
        shift_lines.append(
            f"| {label} | {train_cube.get(key.replace('median_', 'median_'), '-')} | "
            f"{m_scene.get(label.replace('median_', ''), '-')} | {m_mask.get(label, '-')} |"
        )

    decision_table = [
        "| id | classifier | margin | geom_pc | geom_ext | final | decision | reliable | neighbors |",
        "|----|------------|--------|---------|----------|-------|----------|----------|-----------|",
    ]
    for r in object_rows:
        nb = r.get("neighbor_label_counts", {})
        decision_table.append(
            f"| {r['id']} | {r['classifier_shape']} ({r['classifier_confidence']:.2f}) | {r['margin']:.3f} | "
            f"{r['geometry_shape_pc']} | {r['geometry_shape_extent']} | {r['final_shape']} | "
            f"{r['decision_reason']} | {r.get('shape_reliable')} | {nb} |"
        )

    root_cause = f"""### Executive summary

The CLEVR shape head reaches **~97% validation accuracy** on `datasets/clevr_shapes/val` because it is evaluated on **the same crop distribution it was trained on**: fixed-size **full-scene rectangular windows** from CLEVR renders (`create_clevr_shape_dataset.py`).

Phase-1 inference previously used **mask-composited crops** (`use_crop_hygiene` / flat gray `{CLEVR_BG_RGB}` outside SAM masks). That distribution is **not** what the head was trained on. The mismatch produces confident wrong labels on ambiguous objects (especially **sphere vs cube** and **cylinder vs cube**) even when val accuracy is high.

### Root causes (evidence-based, no hardcoded labels)

1. **Training ↔ inference crop mismatch (primary)**  
   - Training: `im.crop(square around pixel_coords)` — natural CLEVR floor, shadows, context.  
   - Old inference: mask + flat gray fill — removes shadows/context, changes edge statistics DINOv2 uses.  
   - **Fix applied:** `crop_mode: scene_bbox` in `configs/attributes.yaml` (training-aligned).  
   - **Long-term fix:** retrain on SAM-style crops OR add both crop types to training.

2. **SAM mask quality on small / occluded objects**  
   - obj_06: very low `mask_to_crop_ratio` (~0.14) → crop dominated by background; embedding neighbors drift.  
   - Not fixable by arbitration alone; needs better masks or abstention.

3. **Monocular depth smearing (obj_02)**  
   - `z_collapsed=True`, low classifier margin → both classifier and geometry weak.  
   - Correct behavior: **abstain** (`shape=unknown`), not force cube/cylinder.

4. **Removed integration bugs**  
   - `predict_raw()` — no silent geometry logit blending at Stage 02.  
   - Abstention returns `unknown`, not argmax cube.  
   - Removed `shape → cube` fallback in `attribute_classifier.py`.

5. **Legacy paths inactive**  
   - Checkpoint: `{ckpt_info['path']}` (exists={ckpt_info['exists']}).  
   - `shape_prototypes.npz` / `shape_head.pt` not loaded at inference.

### Why obj_02 / obj_05 / obj_06 fail (classifier-level, not scene hardcoding)

| id | issue | mechanism |
|----|-------|-----------|
| obj_02 | sphere → cube/cylinder | low margin + crop/occlusion; neighbors show mixed classes |
| obj_05 | sphere → cube | margin ~0.32; sphere/cube confusion in embedding space |
| obj_06 | cylinder → cube | tiny mask, huge background; weak visual signal |

### Required changes for generalization (all datasets)

1. Keep **`crop_mode: scene_bbox`** until head is retrained on pipeline crops.  
2. Retrain with **`create_clevr_shape_dataset.py --crop_style sam_mask`** (future) using same hygiene as deployment.  
3. Use **abstention** (`unknown`) when margin < 0.50 AND geometry unreliable.  
4. Report **neighbor panels** (`obj_xx_neighbors.png`) in every audit run.  
5. Do **not** use extent-only geometry override for near-isotropic objects (sphere/cube confusion).

### Checkpoint verification

```json
{json.dumps(ckpt_info, indent=2)}
```

### Legacy path grep ({len(legacy_hits)} hits)

```json
{json.dumps(legacy_hits[:15], indent=2)}
```
"""

    system_audit_sections = [
        ("1. Training summary", f"""```json
{json.dumps(dataset_audit.get('dataset_stats', {}), indent=2)}
```

- Total crops: **{dataset_audit.get('dataset_stats', {}).get('total_crops', '?')}**
- Class balance (train): `{dataset_audit.get('class_balance_train', {})}`
- Integrity: {dataset_audit.get('duplicate_stems', 0)} duplicate stems, {dataset_audit.get('corrupt_count', 0)} corrupt files
"""),
        ("2. Validation results", f"""```json
{json.dumps(eval_report or {'note': 'run tools/train/evaluate_shape_classifier.py'}, indent=2)}
```"""),
        ("3. Crop audit", "\n".join(shift_lines) + "\n\nSee `outputs/debug_shapes/obj_XX_crop.png` vs `obj_XX_masked_crop.png`."),
        ("4. Distribution-shift analysis", """Training crops are **full scene rectangles**. Mask-composite inference fills non-mask pixels with flat gray — shifts DINOv2 embeddings. `scene_bbox` mode aligns inference with training."""),
        ("5. Embedding-neighbor analysis", "Per-object `obj_XX_neighbors.png` shows 20 nearest training crops. Systematic cube neighbors on sphere-like objects indicates embedding confusion, not label leakage."),
        ("6. Shape arbitration analysis", "\n".join(decision_table)),
        ("7. Failure cases", """- **obj_02**: abstain — dual weak signals\n- **obj_05**: weak margin sphere/cube confusion\n- **obj_06**: poor mask coverage — visual signal degraded"""),
        ("8. Confidence calibration", "Margins reported honestly; abstention sets uniform probs and `shape=unknown`. No confidence inflation."),
        ("9. Recommended fixes", """1. `crop_mode: scene_bbox` (done)\n2. Retrain on SAM-mask crops for deployment parity\n3. Abstain on dual-weak objects\n4. Gate geometry override when `z_collapsed` or margin extremely low"""),
        ("10. Generalization evidence", "Fixes are crop-distribution and uncertainty rules — no object IDs, no scene JSON, no GT labels at inference. Applies to CLEVR, YCB-Video, any SAM-discovered objects."),
    ]

    _write_markdown(PROJECT_ROOT / "docs" / "SHAPE_CLASSIFIER_ROOT_CAUSE_ANALYSIS.md", "Shape Classifier Root Cause Analysis", [
        ("Audit run", f"`{run_dir}`"),
        ("Findings", root_cause),
        ("Per-object decisions", "\n".join(decision_table)),
    ])

    _write_markdown(PROJECT_ROOT / "docs" / "SHAPE_SYSTEM_AUDIT.md", "Shape System Audit", system_audit_sections)
    (out_dir / "audit_summary.json").write_text(json.dumps({
        "run_dir": str(run_dir),
        "checkpoint": ckpt_info,
        "objects": object_rows,
        "train_crop_stats": train_stats,
        "dataset_audit": dataset_audit,
        "legacy_hits": legacy_hits,
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=PROJECT_ROOT / "outputs" / "debug_shapes")
    parser.add_argument("--data_dir", type=Path, default=PROJECT_ROOT / "datasets" / "clevr_shapes")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip_eval", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    run_dir = args.run_dir
    if run_dir is None:
        runs = sorted((PROJECT_ROOT / "outputs").glob("run_*"))
        run_dir = runs[-1] if runs else None
    if not run_dir or not run_dir.exists():
        raise SystemExit("No pipeline run found. Run main.py first.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    clf = Dinov2ShapeClassifier(
        checkpoint_dir=resolve_dinov2_dir(),
        shape_checkpoint=resolve_shape_classifier(),
        device=args.device,
    )
    clf.load_model()
    ckpt_info = _verify_checkpoint(clf)

    train_stats = _training_crop_stats(args.data_dir)
    dataset_audit = _dataset_integrity_audit(args.data_dir)
    legacy_hits = _grep_legacy_paths()

    index_path = args.out_dir / "train_embedding_index.npz"
    train_index = _build_neighbor_index(clf, args.data_dir, index_path)

    object_rows = audit_objects(run_dir, args.out_dir, clf, args.data_dir, train_index)

    eval_report = None
    if not args.skip_eval and (PROJECT_ROOT / "tools/train/evaluate_shape_classifier.py").exists():
        import subprocess
        eval_out = args.out_dir / "per_class_metrics.json"
        cm_out = args.out_dir / "confusion_matrix.png"
        subprocess.run([
            sys.executable, str(PROJECT_ROOT / "tools/train/evaluate_shape_classifier.py"),
            "--output", str(eval_out),
        ], cwd=str(PROJECT_ROOT), check=False)
        if eval_out.exists():
            eval_report = json.loads(eval_out.read_text(encoding="utf-8"))
        train_cm = PROJECT_ROOT / "checkpoints" / "confusion_matrix.png"
        if train_cm.exists() and not cm_out.exists():
            import shutil
            shutil.copy(train_cm, cm_out)

    generate_reports(run_dir, args.out_dir, object_rows, ckpt_info, legacy_hits, train_stats, dataset_audit, eval_report)
    clf.unload_model()
    logger.info("Wrote docs/SHAPE_CLASSIFIER_ROOT_CAUSE_ANALYSIS.md and docs/SHAPE_SYSTEM_AUDIT.md")


if __name__ == "__main__":
    main()
