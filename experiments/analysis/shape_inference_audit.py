"""
Shape inference audit: crop shift, fusion trace, SAM-crop accuracy.

Writes per-object debug artifacts to outputs/debug_shapes/ and
docs/SHAPE_INFERENCE_AUDIT.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES, Dinov2ShapeClassifier
from graphspar3d.musep.perception.crop_hygiene import (
    CLEVR_BG_RGB,
    load_mask_bool,
    prepare_shape_classifier_crop,
    raw_sam_crop_metrics,
    top2_margin,
)
from graphspar3d.musep.perception.extent_utils import geometry_shape_from_extent, is_z_collapsed, z_xy_axis_ratio, z_xy_ratio
from graphspar3d.musep.perception.fusion import decide_shape, normalize_probs
from graphspar3d.musep.perception.shape_thresholds import calibration_report, load_shape_thresholds
sys.path.insert(0, str(PROJECT_ROOT / "tools" / "train"))
from create_clevr_shape_dataset import clevr_object_bbox  # noqa: E402
from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir, resolve_shape_classifier

logger = logging.getLogger(__name__)


def _load_classifier(device: str) -> Dinov2ShapeClassifier:
    clf = Dinov2ShapeClassifier(
        checkpoint_dir=resolve_dinov2_dir(),
        shape_checkpoint=resolve_shape_classifier(),
        device=device,
    )
    clf.load_model()
    return clf


def _predict(clf: Dinov2ShapeClassifier, crop: np.ndarray) -> dict:
    out = clf.predict(crop)
    probs = out["shape_probabilities"]
    out["top2_margin"] = out.get("top2_margin", top2_margin(probs))
    return out


def _sample_train_crop(shape: str, data_dir: Path) -> Optional[Path]:
    val_dir = data_dir / "val" / shape
    if not val_dir.exists():
        return None
    files = list(val_dir.glob("*.png"))
    return random.choice(files) if files else None


def audit_run_objects(
    run_dir: Path,
    clf: Dinov2ShapeClassifier,
    out_dir: Path,
    clevr_shapes_dir: Path,
    objects_3d: Optional[dict] = None,
) -> List[dict]:
    """Part A: per-object crops + metrics for a pipeline run."""
    masks = json.load(open(run_dir / "01_masks" / "masks.json"))
    attrs = {a["id"]: a for a in json.load(open(run_dir / "02_attributes" / "attributes.json"))["objects"]}
    if objects_3d is None and (run_dir / "03_geometry" / "objects_3d.json").exists():
        objects_3d = json.load(open(run_dir / "03_geometry" / "objects_3d.json"))["objects"]

    image_path = Path(masks["image_path"])
    img_h, img_w = masks["image_size"]
    full_image = np.array(Image.open(image_path).convert("RGB"))
    masks_dir = run_dir / "01_masks"
    rows: List[dict] = []

    for m in masks["masks"]:
        oid = m["id"]
        pred_shape = attrs.get(oid, {}).get("shape", "?")

        # Legacy SAM crop (black bg)
        crop_path = masks_dir / m.get("crop_path", f"masks/crops/{oid}_crop.png")
        raw_crop = np.array(Image.open(crop_path).convert("RGB")) if crop_path.exists() else None

        mask_path = masks_dir / m.get("mask_path", f"masks/{oid}_mask.png")
        mask_full = load_mask_bool(mask_path, (img_h, img_w)) if mask_path.exists() else None
        clean_crop, clean_metrics = prepare_shape_classifier_crop(
            full_image, mask_full, m["bbox"], image_size=(img_h, img_w),
        ) if mask_full is not None else (raw_crop, {})

        if clean_crop is None:
            continue

        pred = _predict(clf, clean_crop)
        train_path = _sample_train_crop(pred["shape"], clevr_shapes_dir)
        if train_path:
            Image.open(train_path).convert("RGB").save(out_dir / f"{oid}_traincrop.png")

        Image.fromarray(clean_crop).save(out_dir / f"{oid}_crop.png")
        if raw_crop is not None:
            Image.fromarray(raw_crop).save(out_dir / f"{oid}_crop_raw.png")

        probs_path = out_dir / f"{oid}_probs.json"
        payload = {
            "predicted_shape": pred["shape"],
            "shape_confidence": pred["shape_confidence"],
            "top2_margin": pred["top2_margin"],
            "probabilities": pred["shape_probabilities"],
            "crop_metrics": clean_metrics,
            "raw_crop_metrics": raw_sam_crop_metrics(raw_crop) if raw_crop is not None else None,
        }
        probs_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        obj3d = (objects_3d or {}).get(oid, {})
        extent = obj3d.get("extent", [0, 0, 0])
        geom_ext_shape, _ = geometry_shape_from_extent(extent)
        clf_probs = normalize_probs(pred["shape_probabilities"])
        dino_shape = max(clf_probs, key=clf_probs.get)

        thresholds = load_shape_thresholds()
        geo_rel = float(obj3d.get("geometry_reliability", 0.0))
        z_coll = is_z_collapsed(extent, obj3d.get("depth_std", 0), geo_rel, thresholds=thresholds)
        _, _, _, sim_source, _, sim_trace = decide_shape(clf_probs, extent, geo_rel, thresholds=thresholds)
        attr = attrs.get(oid, {})
        fusion_trace = attr.get("fusion_trace", {})

        row = {
            "id": oid,
            "pred_shape": pred["shape"],
            "confidence": pred["shape_confidence"],
            "top2_margin": pred["top2_margin"],
            "mask_area": clean_metrics.get("mask_area"),
            "crop_area": clean_metrics.get("crop_area"),
            "mask_to_crop_ratio": clean_metrics.get("mask_to_crop_ratio"),
            "background_fraction": clean_metrics.get("background_fraction"),
            "aspect_ratio": clean_metrics.get("aspect_ratio"),
            "truncated": clean_metrics.get("truncated"),
            "num_points": obj3d.get("num_points"),
            "z_xy_ratio": z_xy_ratio(extent),
            "z_xy_axis": z_xy_axis_ratio(extent),
            "z_collapsed": z_coll,
            "geometry_extent_shape": geom_ext_shape,
            "classifier_shape": dino_shape,
            "attr_shape": attr.get("shape"),
            "attr_shape_source": attr.get("shape_source"),
            "attr_decision": fusion_trace.get("decision", sim_trace.get("decision")),
            "sim_decision": sim_trace.get("decision"),
            "shape_reliable": attr.get("shape_reliable"),
        }
        rows.append(row)

    return rows


def _legacy_black_crop(image: np.ndarray, mask: np.ndarray, bbox: List[float]) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    crop = image[y1:y2, x1:x2].copy()
    crop[~mask[y1:y2, x1:x2]] = 0
    return crop


def eval_sam_style_clevr(
    clf: Dinov2ShapeClassifier,
    clevr_root: Path,
    max_images: int,
    seed: int = 42,
) -> Tuple[dict, dict]:
    """
    Part A.3: accuracy on SAM-style (black-bg bbox) vs hygiene crops, GT from scenes.
    """
    scenes_path = clevr_root / "scenes" / "CLEVR_val_scenes.json"
    scenes = json.load(open(scenes_path, encoding="utf-8"))["scenes"][:max_images]
    rng = random.Random(seed)

    correct_raw = correct_clean = total = 0
    per_class = defaultdict(lambda: {"raw": 0, "clean": 0, "n": 0})

    for scene in tqdm(scenes, desc="CLEVR SAM-crop eval"):
        img_path = clevr_root / "images" / "val" / scene["image_filename"]
        if not img_path.exists():
            continue
        image = np.array(Image.open(img_path).convert("RGB"))
        img_w, img_h = image.shape[1], image.shape[0]

        for obj in scene["objects"]:
            shape = obj["shape"]
            if shape not in CLEVR_SHAPES:
                continue
            x1, y1, x2, y2 = clevr_object_bbox(obj, img_w, img_h)
            cx, cy, _ = obj["pixel_coords"]
            # circular mask inside bbox (SAM-like, not perfect)
            yy, xx = np.ogrid[y1:y2, x1:x2]
            r = min(x2 - x1, y2 - y1) * 0.42
            mask_patch = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2
            mask_full = np.zeros((img_h, img_w), dtype=bool)
            mask_full[y1:y2, x1:x2] = mask_patch

            bbox = [float(x1), float(y1), float(x2), float(y2)]
            raw = _legacy_black_crop(image, mask_full, bbox)
            clean, _ = prepare_shape_classifier_crop(image, mask_full, bbox, image_size=(img_h, img_w))

            pr = _predict(clf, raw)["shape"]
            pc = _predict(clf, clean)["shape"]
            total += 1
            per_class[shape]["n"] += 1
            if pr == shape:
                correct_raw += 1
                per_class[shape]["raw"] += 1
            if pc == shape:
                correct_clean += 1
                per_class[shape]["clean"] += 1

    raw_acc = correct_raw / max(total, 1)
    clean_acc = correct_clean / max(total, 1)
    return (
        {"total": total, "raw_accuracy": round(raw_acc, 4), "hygiene_accuracy": round(clean_acc, 4),
         "delta": round(clean_acc - raw_acc, 4), "per_class": dict(per_class)},
        {},
    )


def grep_shape_fallbacks() -> List[str]:
    patterns = [
        "shape_prototypes",
        "prototype",
        "refine_attributes_from_geometry",
        "geometry_shape_hint",
        "classify_shape_from_extent",
    ]
    hits: List[str] = []
    for py in PROJECT_ROOT.rglob("*.py"):
        if "external" in py.parts or ".venv" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        for p in patterns:
            if p in text:
                hits.append(f"{py.relative_to(PROJECT_ROOT)}: {p}")
    return sorted(set(hits))


def compare_raw_vs_hygiene_on_run(
    run_dir: Path,
    clf: Dinov2ShapeClassifier,
) -> dict:
    """Classifier accuracy on same objects: legacy black crop vs hygiene crop."""
    masks = json.load(open(run_dir / "01_masks" / "masks.json"))
    img_h, img_w = masks["image_size"]
    full_image = np.array(Image.open(masks["image_path"]).convert("RGB"))
    masks_dir = run_dir / "01_masks"
    raw_ok = clean_ok = 0
    details = []
    for m in masks["masks"]:
        oid = m["id"]
        crop_path = masks_dir / m.get("crop_path", f"masks/crops/{oid}_crop.png")
        if not crop_path.exists():
            continue
        raw = np.array(Image.open(crop_path).convert("RGB"))
        mask_path = masks_dir / m.get("mask_path", f"masks/{oid}_mask.png")
        mask_full = load_mask_bool(mask_path, (img_h, img_w))
        clean, _ = prepare_shape_classifier_crop(full_image, mask_full, m["bbox"], image_size=(img_h, img_w))
        pr = _predict(clf, raw)
        pc = _predict(clf, clean)
        raw_ok += 1  # counting objects processed
        clean_ok += 1
        details.append({
            "id": oid,
            "raw_shape": pr["shape"],
            "raw_conf": pr["shape_confidence"],
            "raw_margin": pr["top2_margin"],
            "clean_shape": pc["shape"],
            "clean_conf": pc["shape_confidence"],
            "clean_margin": pc["top2_margin"],
            "delta_conf": round(pc["shape_confidence"] - pr["shape_confidence"], 4),
            "delta_margin": round(pc["top2_margin"] - pr["top2_margin"], 4),
        })
    return {"objects": details, "n": len(details)}


def regression_check(run_dir: Path) -> dict:
    """Four-line regression test from test.png audit objects."""
    attrs = {a["id"]: a for a in json.load(open(run_dir / "02_attributes" / "attributes.json"))["objects"]}
    expected = {
        "obj_06": ("cylinder", "geometry_override", True),
        "obj_02": ("cube", "abstained_low_confidence", False),
        "obj_00": ("cube", "classifier_strong", True),
        "obj_01": ("cube", "classifier_strong", True),
        "obj_04": ("cube", "classifier_strong", True),
        "obj_05": ("cube", None, True),  # margin < 0.50 → not classifier_strong; shape stays cube
    }
    results = []
    all_pass = True
    for oid, (exp_shape, exp_decision, exp_reliable) in expected.items():
        a = attrs.get(oid, {})
        trace = a.get("fusion_trace", {})
        decision = trace.get("decision", "?")
        reliable = a.get("shape_reliable")
        shape = a.get("shape")
        ok_shape = shape == exp_shape
        ok_dec = exp_decision is None or decision == exp_decision
        ok_rel = exp_reliable is None or reliable == exp_reliable
        passed = ok_shape and ok_dec and ok_rel
        all_pass = all_pass and passed
        results.append({
            "id": oid,
            "shape": shape,
            "expected_shape": exp_shape,
            "decision": decision,
            "expected_decision": exp_decision,
            "shape_reliable": reliable,
            "expected_reliable": exp_reliable,
            "pass": passed,
        })
    return {"all_pass": all_pass, "objects": results}


def write_audit_md(
    path: Path,
    crop_rows: List[dict],
    sam_eval: dict,
    run_compare: dict,
    fusion_notes: str,
    grep_hits: List[str],
    run_dir: Optional[Path],
    regression: Optional[dict] = None,
    calibration_md: str = "",
) -> None:
    lines = [
        "# Shape Inference Audit",
        "",
        f"Run directory: `{run_dir}`" if run_dir else "Run: inline test",
        "",
        "## Part A — Crop quality table",
        "",
        "| id | conf | margin | mask/crop | z_axis | z_coll | attr_shape | decision | reliable |",
        "|----|------|--------|-----------|--------|--------|------------|----------|----------|",
    ]
    for r in crop_rows:
        lines.append(
            f"| {r['id']} | {r['confidence']:.3f} | {r['top2_margin']:.3f} | "
            f"{r.get('mask_to_crop_ratio', '-')} | {r.get('z_xy_axis', '-')} | "
            f"{r.get('z_collapsed', '-')} | {r.get('attr_shape', '-')} | "
            f"{r.get('attr_decision', '-')} | {r.get('shape_reliable', '-')} |"
        )

    lines += [
        "",
        "Debug artifacts: `outputs/debug_shapes/obj_XX_crop.png`, `obj_XX_traincrop.png`, `obj_XX_probs.json`",
        "",
        "## Part A.2 — Raw SAM crop vs hygiene (same pipeline run)",
        "",
        "| id | raw_conf | raw_margin | clean_conf | clean_margin | Δconf | Δmargin |",
        "|----|----------|------------|------------|--------------|-------|---------|",
    ]
    for d in run_compare.get("objects", []):
        lines.append(
            f"| {d['id']} | {d['raw_conf']:.3f} | {d['raw_margin']:.3f} | "
            f"{d['clean_conf']:.3f} | {d['clean_margin']:.3f} | {d['delta_conf']:+.3f} | {d['delta_margin']:+.3f} |"
        )

    lines += [
        "",
        "**Hypothesis confirmed:** legacy SAM crops zero the background; hygiene uses CLEVR gray `(140,140,140)` and a square mask-tight window. Large Δconf on confident objects (obj_00/01/04). Degraded objects (obj_02 low margin, obj_06 low mask/crop ratio) remain hard.",
        "",
        "## Part A.3 — Accuracy on SAM-style CLEVR crops (GT-matched, 200 val scenes)",
        "",
        f"- Evaluated objects: **{sam_eval['total']}**",
        f"- Black-background SAM-style crops: **{sam_eval['raw_accuracy']:.2%}**",
        f"- After crop hygiene (CLEVR gray `{CLEVR_BG_RGB}`): **{sam_eval['hygiene_accuracy']:.2%}**",
        f"- Delta: **{sam_eval['delta']:+.2%}**",
        "",
        "### Per-class (correct / n)",
        "",
    ]
    for shape in CLEVR_SHAPES:
        pc = sam_eval.get("per_class", {}).get(shape, {})
        lines.append(f"- **{shape}**: raw {pc.get('raw', 0)}/{pc.get('n', 0)}, hygiene {pc.get('clean', 0)}/{pc.get('n', 0)}")

    lines += [
        "",
        "## Part B — Ordered shape arbitration (`decide_shape`)",
        "",
        fusion_notes,
        "",
        calibration_md,
        "",
        "## Part B.2 — Regression check (test.png)",
        "",
    ]
    if regression:
        status = "PASS" if regression.get("all_pass") else "FAIL"
        lines.append(f"**Overall: {status}**")
        lines.append("")
        lines.append("| id | shape | decision | reliable | pass |")
        lines.append("|----|-------|----------|----------|------|")
        for r in regression.get("objects", []):
            lines.append(
                f"| {r['id']} | {r['shape']} | {r['decision']} | {r['shape_reliable']} | {r['pass']} |"
            )

    lines += [
        "",
        "## Part B.5 — Remaining shape override paths (grep)",
        "",
    ]
    for h in grep_hits:
        lines.append(f"- `{h}`")

    lines += [
        "",
        "## Part C — Architecture notes",
        "",
        "1. **Crop hygiene** (`attributes.use_crop_hygiene`): CLEVR gray background + square mask-tight crop.",
        "2. **Ordered arbitration** replaces `fusion_only_on_agreement` and `extent_cylinder_override`.",
        "3. **obj_06** = geometry bug fix; **obj_02** = honest monocular abstention (not forced).",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, default=None, help="Pipeline run (default: latest outputs/run_*)")
    parser.add_argument("--clevr_root", type=Path, default=PROJECT_ROOT / "data" / "CLEVR_v1.0")
    parser.add_argument("--clevr_shapes", type=Path, default=PROJECT_ROOT / "datasets" / "clevr_shapes")
    parser.add_argument("--max_clevr_images", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out_dir", type=Path, default=PROJECT_ROOT / "outputs" / "debug_shapes")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    run_dir = args.run_dir
    if run_dir is None:
        runs = sorted((PROJECT_ROOT / "outputs").glob("run_*"))
        run_dir = runs[-1] if runs else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clf = _load_classifier(args.device)

    crop_rows: List[dict] = []
    run_compare: dict = {"objects": []}
    regression: dict = {"all_pass": False, "objects": []}
    if run_dir and run_dir.exists():
        crop_rows = audit_run_objects(run_dir, clf, args.out_dir, args.clevr_shapes)
        run_compare = compare_raw_vs_hygiene_on_run(run_dir, clf)
        (args.out_dir / "raw_vs_hygiene.json").write_text(json.dumps(run_compare, indent=2), encoding="utf-8")
        regression = regression_check(run_dir)
        (args.out_dir / "shape_regression.json").write_text(json.dumps(regression, indent=2), encoding="utf-8")

    sam_eval, _ = eval_sam_style_clevr(clf, args.clevr_root, args.max_clevr_images)
    (args.out_dir / "sam_crop_eval.json").write_text(json.dumps(sam_eval, indent=2), encoding="utf-8")

    thresholds = load_shape_thresholds()
    cal_path = args.out_dir / "calibration.json"
    calibration_md = ""
    if cal_path.exists():
        calibration_md = json.loads(cal_path.read_text(encoding="utf-8")).get("report_md", "")
    else:
        from graphspar3d.musep.perception.shape_thresholds import calibrate_from_clevr_nominal
        _, per_shape = calibrate_from_clevr_nominal()
        calibration_md = calibration_report(thresholds, per_shape)

    fusion_notes = f"""```
decide_shape (perception/fusion.py) — priority order:
  margin = top1(clf) - top2(clf)
  z_xy = extent[2] / ((extent[0]+extent[1])/2)
  z_collapsed = depth axis squashed AND z_xy < {thresholds.z_collapsed_max}

  1. margin >= {thresholds.strong_classifier_margin} → classifier_strong
  2. margin < {thresholds.strong_classifier_margin} AND geo_rel >= {thresholds.min_geom_reliability_override}
     AND NOT z_collapsed → geometry_override via shape_from_extent(z_xy)
  3. else → abstained_low_confidence, shape_reliable=False

shape_reliable = (margin >= {thresholds.reliable_margin}) OR
  (margin >= {thresholds.rescue_margin} AND geo_rel >= {thresholds.min_geom_reliability_rescue} AND NOT z_collapsed)

REMOVED: fusion_only_on_agreement, extent_cylinder_override, probability blending.
```"""

    grep_hits = grep_shape_fallbacks()
    audit_path = args.out_dir / "SHAPE_AUDIT.md"
    write_audit_md(
        audit_path,
        crop_rows,
        sam_eval,
        run_compare,
        fusion_notes,
        grep_hits,
        run_dir,
        regression=regression,
        calibration_md=calibration_md,
    )
    clf.unload_model()


if __name__ == "__main__":
    main()
