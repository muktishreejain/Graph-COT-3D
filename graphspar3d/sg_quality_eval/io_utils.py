"""Discovery and loading of predicted / ground-truth scene graph JSON pairs.

Two directory layouts are supported:

1. ``--root DIR`` where each image has its own sub-directory containing both
   ``scene_graph.json`` (prediction) and ``gt_scene_graph.json`` (ground
   truth), optionally alongside ``predictions.json`` / ``reasoning_trace.json``
   for the symbolic-executability analysis. This matches the layout produced
   by the GraphSpaR-3D pipeline under ``outputs/<run>/<split>/image_XXXXXX/``.

2. ``--pred-dir DIR1 --gt-dir DIR2`` where predicted and ground-truth scene
   graphs live in two separate flat directories and are matched by file stem
   (e.g. ``image_000000.json`` in both).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class ScenePair:
    """A single matched (prediction, ground-truth) scene graph on disk."""

    image_id: str
    pred_path: Path
    gt_path: Path
    predictions_path: Optional[Path] = None
    reasoning_trace_path: Optional[Path] = None


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def discover_pairs_from_root(
    root: Path,
    pred_name: str = "scene_graph.json",
    gt_name: str = "gt_scene_graph.json",
    predictions_name: str = "predictions.json",
    reasoning_trace_name: str = "reasoning_trace.json",
) -> List[ScenePair]:
    """Find per-image sub-directories under ``root`` holding both graphs."""
    pairs: List[ScenePair] = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        pred_path = sub / pred_name
        gt_path = sub / gt_name
        if not (pred_path.exists() and gt_path.exists()):
            continue
        pred_json = sub / predictions_name
        trace_json = sub / reasoning_trace_name
        pairs.append(
            ScenePair(
                image_id=sub.name,
                pred_path=pred_path,
                gt_path=gt_path,
                predictions_path=pred_json if pred_json.exists() else None,
                reasoning_trace_path=trace_json if trace_json.exists() else None,
            )
        )
    return pairs


def discover_pairs_from_flat_dirs(pred_dir: Path, gt_dir: Path) -> List[ScenePair]:
    """Match predicted/ground-truth graphs living in two flat directories by stem."""
    pred_files = {p.stem: p for p in pred_dir.glob("*.json")}
    gt_files = {p.stem: p for p in gt_dir.glob("*.json")}
    common = sorted(set(pred_files) & set(gt_files))
    return [
        ScenePair(image_id=stem, pred_path=pred_files[stem], gt_path=gt_files[stem])
        for stem in common
    ]


def load_pair_graphs(pair: ScenePair) -> tuple[dict, dict]:
    """Load raw JSON dicts for a matched (prediction, ground-truth) pair."""
    return load_json(pair.pred_path), load_json(pair.gt_path)
