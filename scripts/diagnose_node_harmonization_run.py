#!/usr/bin/env python3
"""Diagnose node_harmonization_n500 vs baseline n500."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
NEW = PROJECT / "outputs/clevr_spatialocc_10k/node_harmonization_n500"
OLD = PROJECT / "outputs/background_filter_eval/n500"


def _load_attrs(folder: Path) -> list:
    p = folder / "02_attributes/attributes.json"
    if not p.is_file():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("objects", [])


def _load_sg(folder: Path) -> dict:
    for rel in ("05_scene_graph/scene_graph.json", "scene_graph.json"):
        p = folder / rel
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _image_dirs(root: Path) -> list[Path]:
    return sorted(root.glob("image_*"))


def analyze_root(root: Path, label: str) -> dict:
    shape_sources = Counter()
    guard_applied = 0
    shape_mismatch_clf = 0
    total_objs = 0
    node_counts = []
    non_contiguous = 0
    folders = _image_dirs(root)

    for folder in folders:
        attrs = _load_attrs(folder)
        sg = _load_sg(folder)
        nodes = sg.get("nodes", [])
        node_counts.append(len(nodes))
        ids = sorted(n.get("id", "") for n in nodes)
        expected = [f"obj_{i:02d}" for i in range(len(nodes))]
        if ids != expected:
            non_contiguous += 1

        for a in attrs:
            total_objs += 1
            src = a.get("shape_source", "?")
            shape_sources[src] += 1
            ft = a.get("fusion_trace") or {}
            if (ft.get("cylinder_guard") or {}).get("guard_applied"):
                guard_applied += 1
            clf = str(a.get("classifier_shape", a.get("shape", ""))).lower()
            final = str(a.get("shape", "")).lower()
            if clf and final and clf != final:
                shape_mismatch_clf += 1

    return {
        "label": label,
        "images": len(folders),
        "total_objects": total_objs,
        "mean_nodes": round(sum(node_counts) / max(len(node_counts), 1), 2),
        "non_contiguous_id_graphs": non_contiguous,
        "cylinder_guard_applied": guard_applied,
        "classifier_vs_final_shape_mismatch": shape_mismatch_clf,
        "shape_source_counts": dict(shape_sources.most_common(20)),
    }


def compare_shapes(img_idx: int = 0) -> dict:
    nf = NEW / f"image_{img_idx:06d}"
    of = OLD / f"image_{img_idx:06d}"
    rows = []
    old_by_id = {a["id"]: a for a in _load_attrs(of)}
    for a in _load_attrs(nf):
        oid = a["id"]
        o = old_by_id.get(oid, {})
        rows.append({
            "id": oid,
            "old_shape": o.get("shape"),
            "new_shape": a.get("shape"),
            "classifier": a.get("classifier_shape"),
            "source": a.get("shape_source"),
            "guard": (a.get("fusion_trace") or {}).get("cylinder_guard", {}).get("guard_reason"),
        })
    return {"image": img_idx, "objects": rows}


def main() -> None:
    new_stats = analyze_root(NEW, "node_harmonization_n500")
    old_stats = analyze_root(OLD, "background_filter_n500")

    results_path = NEW / "clevr_results.json"
    correct = 0
    total = 0
    if results_path.is_file():
        rows = json.loads(results_path.read_text(encoding="utf-8"))
        total = len(rows)
        correct = sum(1 for r in rows if r.get("correct"))

    report = {
        "accuracy": {"correct": correct, "total": total, "pct": round(100 * correct / max(total, 1), 2)},
        "new_run": new_stats,
        "baseline": old_stats,
        "sample_image_000000": compare_shapes(0),
        "sample_image_000003": compare_shapes(3),
    }
    out = NEW / "diagnostic_vs_baseline.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
