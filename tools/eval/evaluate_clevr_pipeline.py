"""
tools/eval/evaluate_clevr_pipeline.py — CLEVR quantitative evaluation for Phase-1.

Usage:
    python tools/eval/evaluate_clevr_pipeline.py --run_dir outputs/run_xxx
    python tools/eval/evaluate_clevr_pipeline.py --run_dir outputs/run_xxx \\
        --clevr_scenes data/CLEVR_v1.0/scenes/CLEVR_val_scenes.json --scene_index 0
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

RELATION_MAP = {
    "left": "left_of",
    "right": "right_of",
    "front": "front_of",
    "behind": "behind_of",
    "left_of": "left_of",
    "right_of": "right_of",
    "front_of": "front_of",
    "behind_of": "behind_of",
}
SPATIAL_RELS = ("left_of", "right_of", "front_of", "behind_of")


def _resolve_paths(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    masks = run_dir / "01_masks"
    if not masks.exists():
        masks = run_dir / "02_segmentation" if (run_dir / "02_segmentation").exists() else run_dir / "01_detection_attributes"
    attr = run_dir / "02_attributes"
    if not attr.exists():
        attr = run_dir / "01_detection_attributes"
    geom = run_dir / "03_geometry"
    if not geom.exists():
        geom = run_dir / "03_geometry_lifting" if (run_dir / "03_geometry_lifting").exists() else run_dir / "05_object_lifting"
    sg = run_dir / "05_scene_graph"
    if not sg.exists():
        sg = run_dir / "04_scene_graph" if (run_dir / "04_scene_graph").exists() else run_dir / "06_scene_graph"
    final = run_dir / "final_objects.json"
    return {"masks": masks, "attr": attr, "geom": geom, "sg": sg, "final": final, "run": run_dir}


def _load_predictions(paths: dict) -> Tuple[List[dict], dict, dict]:
    if paths["final"].exists():
        with open(paths["final"]) as f:
            data = json.load(f)
        preds = data["objects"]
    else:
        attr_path = paths["attr"] / "attributes.json"
        geom_path = paths["geom"] / "objects_3d.json"
        with open(attr_path) as f:
            attrs = json.load(f)["objects"]
        with open(geom_path) as f:
            objs3d = json.load(f)["objects"]
        preds = []
        for a in attrs:
            o3 = objs3d.get(a["id"], {})
            preds.append({
                "id": a["id"],
                "color": a.get("color"),
                "shape": a.get("shape"),
                "material": a.get("material"),
                "size": a.get("size"),
                "bbox": o3.get("bbox", [0, 0, 1, 1]),
                "centroid": o3.get("centroid", [0, 0, 0]),
                "confidence": a.get("confidence", {}),
                "shape_confidence": a.get("shape_confidence", 0),
            })

    sg_path = paths["sg"] / "scene_graph.json"
    scene_graph = json.load(open(sg_path)) if sg_path.exists() else {"nodes": [], "edges": []}
    return preds, scene_graph, {}


def _clevr_bbox_from_pixel(pixel_coords: List[float], image_size: Tuple[int, int] = (320, 480)) -> List[float]:
    """Approximate 2D bbox from CLEVR pixel_coords [x, y, r]."""
    x, y, r = pixel_coords[:3]
    return [x - r, y - r, x + r, y + r]


def _load_clevr_scene(scenes_path: Path, scene_index: int) -> Optional[dict]:
    if not scenes_path.exists():
        return None
    with open(scenes_path) as f:
        scenes = json.load(f)["scenes"]
    if scene_index < 0 or scene_index >= len(scenes):
        return None
    scene = scenes[scene_index]
    gt_objects = []
    for i, obj in enumerate(scene.get("objects", [])):
        gt_objects.append({
            "id": f"gt_{i:02d}",
            "color": obj["color"],
            "shape": obj["shape"],
            "material": obj["material"],
            "size": obj["size"],
            "centroid": obj.get("3d_coords", [0, 0, 0]),
            "bbox": _clevr_bbox_from_pixel(obj.get("pixel_coords", [160, 240, 30])),
        })
    gt_edges: Set[Tuple[str, str, str]] = set()
    for rel in scene.get("relationships", []):
        subj = f"gt_{rel['subject']:02d}"
        obj = f"gt_{rel['object']:02d}"
        pred = RELATION_MAP.get(rel["predicate"], rel["predicate"])
        if pred in SPATIAL_RELS:
            gt_edges.add((subj, obj, pred))
    return {"objects": gt_objects, "edges": gt_edges, "scene_index": scene_index}


def _prf1(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def evaluate_attributes(preds: List[dict], gt_objects: List[dict], pairs: List[Tuple[int, int, float]]) -> dict:
    from graphspar3d.utils.hungarian_matching import match_by_id_map

    mapping = match_by_id_map(preds, gt_objects, pairs)
    metrics = {"color": [], "shape": [], "material": [], "size": [], "object": []}
    conf = {"color": [], "shape": [], "material": [], "size": []}
    correct = {"color": [], "shape": [], "material": [], "size": []}

    for pred in preds:
        pid = pred["id"]
        if pid not in mapping:
            continue
        gt = mapping[pid]
        for attr in ("color", "shape", "material", "size"):
            ok = pred.get(attr) == gt.get(attr)
            metrics[attr].append(1.0 if ok else 0.0)
            c = pred.get("confidence", {})
            if attr == "shape":
                conf_val = pred.get("shape_confidence", c.get("shape", 0.5))
            else:
                conf_val = c.get(attr, 0.5) if isinstance(c, dict) else 0.5
            conf[attr].append(float(conf_val))
            correct[attr].append(ok)
        metrics["object"].append(1.0 if all(
            pred.get(a) == gt.get(a) for a in ("color", "shape", "material", "size")
        ) else 0.0)

    def _acc(vals: List[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    return {
        "color_accuracy": _acc(metrics["color"]),
        "shape_accuracy": _acc(metrics["shape"]),
        "material_accuracy": _acc(metrics["material"]),
        "size_accuracy": _acc(metrics["size"]),
        "object_accuracy": _acc(metrics["object"]),
        "num_matched": len(mapping),
        "calibration_inputs": {
            "color": (conf["color"], correct["color"]),
            "shape": (conf["shape"], correct["shape"]),
            "material": (conf["material"], correct["material"]),
            "size": (conf["size"], correct["size"]),
        },
    }


def evaluate_relations(
    scene_graph: dict,
    gt_edges: Set[Tuple[str, str, str]],
    id_map: Dict[str, str],
) -> dict:
    pred_edges: Set[Tuple[str, str, str]] = set()
    rel_conf: Dict[str, List[float]] = defaultdict(list)
    for e in scene_graph.get("edges", []):
        rel = e.get("relation", "")
        if rel not in SPATIAL_RELS:
            continue
        src = id_map.get(e.get("source", ""), e.get("source", ""))
        tgt = id_map.get(e.get("target", ""), e.get("target", ""))
        pred_edges.add((src, tgt, rel))
        rel_conf[rel].append(float(e.get("features", {}).get("relation_confidence", 0.7)))

    per_rel = {}
    all_tp = all_fp = all_fn = 0
    for rel in SPATIAL_RELS:
        gt_r = {(s, t, r) for s, t, r in gt_edges if r == rel}
        pred_r = {(s, t, r) for s, t, r in pred_edges if r == rel}
        tp = len(gt_r & pred_r)
        fp = len(pred_r - gt_r)
        fn = len(gt_r - pred_r)
        per_rel[rel] = {**_prf1(tp, fp, fn), "support_gt": len(gt_r)}
        all_tp += tp
        all_fp += fp
        all_fn += fn

    return {"per_relation": per_rel, "macro": _prf1(all_tp, all_fp, all_fn)}


def evaluate_geometry(preds: List[dict], gt_objects: List[dict], pairs: List[Tuple[int, int, float]]) -> dict:
    from graphspar3d.utils.umeyama_alignment import alignment_errors

    if not pairs:
        return {"centroid_error_mean": None, "depth_error_mean": None, "position_error_rmse": None, "num_matched": 0}

    pred_pts = np.array([preds[p]["centroid"] for p, _, _ in pairs], dtype=np.float64)
    gt_pts = np.array([gt_objects[g]["centroid"] for _, g, _ in pairs], dtype=np.float64)
    return alignment_errors(pred_pts, gt_pts)


def evaluate_graph(
    preds: List[dict],
    gt_objects: List[dict],
    scene_graph: dict,
    gt_edges: Set[Tuple[str, str, str]],
    pairs: List[Tuple[int, int, float]],
) -> dict:
    from graphspar3d.utils.hungarian_matching import match_by_id_map

    mapping = match_by_id_map(preds, gt_objects, pairs)
    pred_to_gt = {pid: gt["id"] for pid, gt in mapping.items()}

    node_correct = 0
    for pred in preds:
        if pred["id"] not in mapping:
            continue
        gt = mapping[pred["id"]]
        if all(pred.get(a) == gt.get(a) for a in ("color", "shape", "material", "size")):
            node_correct += 1
    node_acc = node_correct / max(len(mapping), 1)

    pred_edges: Set[Tuple[str, str, str]] = set()
    for e in scene_graph.get("edges", []):
        rel = e.get("relation", "")
        if rel not in SPATIAL_RELS:
            continue
        src_gt = pred_to_gt.get(e.get("source"))
        tgt_gt = pred_to_gt.get(e.get("target"))
        if src_gt and tgt_gt:
            pred_edges.add((src_gt, tgt_gt, rel))

    if gt_edges:
        edge_acc = len(pred_edges & gt_edges) / len(gt_edges)
        graph_acc = edge_acc * node_acc
    else:
        edge_acc = graph_acc = 0.0

    return {
        "node_accuracy": round(node_acc, 4),
        "edge_accuracy": round(edge_acc, 4),
        "graph_accuracy": round(graph_acc, 4),
        "num_pred_edges": len(pred_edges),
        "num_gt_edges": len(gt_edges),
    }


def run_evaluation(
    run_dir: Path,
    clevr_scenes: Optional[Path] = None,
    scene_index: int = 0,
    output_dir: Optional[Path] = None,
) -> dict:
    paths = _resolve_paths(run_dir)
    preds, scene_graph, _ = _load_predictions(paths)
    output_dir = Path(output_dir or paths["run"] / "evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_scene = None
    if clevr_scenes:
        gt_scene = _load_clevr_scene(Path(clevr_scenes), scene_index)

    result = {"run_dir": str(run_dir), "gt_available": gt_scene is not None}

    if gt_scene is None:
        # Diagnostic mode without GT
        attr_metrics = {
            "color_accuracy": None,
            "shape_accuracy": None,
            "material_accuracy": None,
            "size_accuracy": None,
            "object_accuracy": None,
            "num_matched": 0,
            "note": "CLEVR ground truth not available — run with --clevr_scenes",
        }
        rel_metrics = {"per_relation": {}, "macro": {}, "note": "no_gt"}
        geom_metrics = {"note": "no_gt", "num_matched": 0}
        graph_metrics = {
            "node_accuracy": None,
            "edge_accuracy": None,
            "graph_accuracy": None,
            "num_nodes": len(scene_graph.get("nodes", [])),
            "num_edges": len(scene_graph.get("edges", [])),
            "note": "no_gt",
        }
    else:
        from graphspar3d.utils.hungarian_matching import match_objects_hungarian

        gt_objects = gt_scene["objects"]
        pairs = match_objects_hungarian(preds, gt_objects, cost_mode="iou", iou_threshold=0.05)
        attr_out = evaluate_attributes(preds, gt_objects, pairs)
        calibration_inputs = attr_out.pop("calibration_inputs", {})
        attr_metrics = attr_out

        pred_to_gt = {}
        for pi, gi, _ in pairs:
            pred_to_gt[preds[pi]["id"]] = gt_objects[gi]["id"]
        rel_metrics = evaluate_relations(scene_graph, gt_scene["edges"], pred_to_gt)
        geom_metrics = evaluate_geometry(preds, gt_objects, pairs)
        graph_metrics = evaluate_graph(preds, gt_objects, scene_graph, gt_scene["edges"], pairs)

        # Relation calibration from edge confidences vs correctness
        rel_conf, rel_correct = [], []
        for e in scene_graph.get("edges", []):
            rel = e.get("relation", "")
            if rel not in SPATIAL_RELS:
                continue
            src_gt = pred_to_gt.get(e.get("source"))
            tgt_gt = pred_to_gt.get(e.get("target"))
            if not src_gt or not tgt_gt:
                continue
            ok = (src_gt, tgt_gt, rel) in gt_scene["edges"]
            rel_conf.append(float(e.get("features", {}).get("relation_confidence", 0.7)))
            rel_correct.append(ok)
        calibration_inputs["relation"] = (rel_conf, rel_correct)

        cal_dir = PROJECT_ROOT / "outputs" / "evaluation" / "calibration"
        from graphspar3d.utils.calibration import save_ece_report
        for name, (confs, corrs) in calibration_inputs.items():
            if confs:
                save_ece_report(name, confs, corrs, cal_dir)

    for name, data in [
        ("attribute_metrics", attr_metrics),
        ("relation_metrics", rel_metrics),
        ("geometry_metrics", geom_metrics),
        ("graph_metrics", graph_metrics),
    ]:
        with open(output_dir / f"{name}.json", "w") as f:
            json.dump(data, f, indent=2)

    result["outputs"] = {k: str(output_dir / f"{k}.json") for k in
                         ("attribute_metrics", "relation_metrics", "geometry_metrics", "graph_metrics")}
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--clevr_scenes", default="data/CLEVR_v1.0/scenes/CLEVR_val_scenes.json")
    p.add_argument("--scene_index", type=int, default=0)
    p.add_argument("--output_dir", default=None)
    args = p.parse_args()

    clevr = Path(args.clevr_scenes)
    if not clevr.exists():
        clevr = None

    result = run_evaluation(
        Path(args.run_dir),
        clevr_scenes=clevr,
        scene_index=args.scene_index,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
