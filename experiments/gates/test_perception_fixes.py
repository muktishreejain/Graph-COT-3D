#!/usr/bin/env python3
"""Run perception pipeline on N val images and report recall + size accuracy."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.attribute_eval import _match_pairs, _node_attr, _pred_centroids, _gt_centroids
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.perception_audit import audit_node_recall_detailed, audit_size
from graphspar3d.pipeline.end_to_end import run_pipeline
from graphspar3d.pipeline_io.output_manager import OutputManager


def _metrics_for_folder(folder: Path, gt_objects: list) -> dict:
    sg_path = folder / "05_scene_graph" / "scene_graph.json"
    if not sg_path.is_file():
        sg_path = folder / "scene_graph.json"
    if not sg_path.is_file():
        return {}
    sg = json.loads(sg_path.read_text(encoding="utf-8"))
    pred = _pred_centroids(sg)
    gt = _gt_centroids(gt_objects)
    pairs = _match_pairs(
        [(a, b, c, n) for a, b, c, n in pred],
        [(i, x, y, o) for i, x, y, o in gt],
        max_dist=28.0,
    )
    size_ok = sum(
        1 for p, g in pairs
        if _node_attr(p, "size") == str(g.get("size", "")).lower()
    )
    return {
        "pred_count": len(pred),
        "gt_count": len(gt_objects),
        "recall": len(pairs) / max(len(gt_objects), 1),
        "precision": len(pairs) / max(len(pred), 1),
        "size_accuracy": size_ok / max(len(pairs), 1),
        "matched": len(pairs),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "perception_fix_test")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    images_dir, _, scenes_path = resolve_paths("clevr", "val", cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    out_base = args.out.resolve()
    out_base.mkdir(parents=True, exist_ok=True)
    config_dir = PROJECT_ROOT / "configs"

    per_image = []
    t_total = 0.0
    for idx in args.indices:
        scene = scenes_by_index[idx]
        image_fn = scene["image_filename"]
        image_path = images_dir / image_fn
        folder = out_base / f"image_{idx:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        mgr = OutputManager(folder)

        print(f"\n=== Image {idx}: {image_fn} (GT objects={len(scene['objects'])}) ===")
        t0 = time.perf_counter()
        run_pipeline(
            image_path=image_path,
            output_base=folder,
            config_dir=config_dir,
            device=args.device,
            out=mgr,
            skip_visualizations=True,
            run_phases_06_09=False,
        )
        elapsed = time.perf_counter() - t0
        t_total += elapsed

        m = _metrics_for_folder(folder, scene["objects"])
        m["image_index"] = idx
        m["image_filename"] = image_fn
        m["time_s"] = round(elapsed, 2)
        masks_json = folder / "01_masks" / "masks.json"
        if masks_json.is_file():
            m["mask_count"] = json.loads(masks_json.read_text()).get("num_masks", 0)
        small_rep = folder / "01_masks" / "small_object_report.json"
        if small_rep.is_file():
            m["small_object_report"] = json.loads(small_rep.read_text(encoding="utf-8"))
        per_image.append(m)
        print(
            f"  masks={m.get('mask_count')} pred={m.get('pred_count')} gt={m.get('gt_count')} "
            f"recall={m.get('recall', 0):.3f} size_acc={m.get('size_accuracy', 0):.3f} "
            f"time={elapsed:.1f}s"
        )

    n_match = sum(m.get("matched", 0) for m in per_image)
    n_gt = sum(m.get("gt_count", 0) for m in per_image)
    n_pred = sum(m.get("pred_count", 0) for m in per_image)
    size_correct = sum(m.get("size_accuracy", 0) * m.get("matched", 0) for m in per_image)

    summary = {
        "images": args.indices,
        "object_recall": round(n_match / max(n_gt, 1), 4),
        "object_precision": round(n_match / max(n_pred, 1), 4),
        "size_accuracy": round(size_correct / max(n_match, 1), 4),
        "total_time_s": round(t_total, 2),
        "per_image": per_image,
    }
    (out_base / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    audit_dir = out_base / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    size_audit = audit_size(out_base, "clevr", "val", cfg)
    recall_audit = audit_node_recall_detailed(out_base, "clevr", "val", cfg)
    (audit_dir / "size_audit.json").write_text(json.dumps(size_audit, indent=2), encoding="utf-8")
    (audit_dir / "node_recall.json").write_text(json.dumps(recall_audit, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("AGGREGATE (perception fixes test)")
    print("=" * 60)
    print(f"Object recall:    {summary['object_recall']:.1%}")
    print(f"Object precision: {summary['object_precision']:.1%}")
    print(f"Size accuracy:    {summary['size_accuracy']:.1%}")
    print(f"VGGT size acc:    {size_audit.get('accuracy_vggt_size', 'n/a')}")
    print(f"Final size acc:   {size_audit.get('accuracy_final_size', 'n/a')}")
    print(f"Total time:       {summary['total_time_s']:.1f}s")
    print(f"Output:           {out_base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
