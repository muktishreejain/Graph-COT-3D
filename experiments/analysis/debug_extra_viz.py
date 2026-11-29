#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graphspar3d.benchmark.analysis.extra_node_analysis import collect_extra_nodes, _load_folder_data, _save_visualization
import json
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path

cfg = load_clevr_config("configs/clevr_spatialocc_10k.yaml")
spatial_path = resolve_spatial_questions_path(cfg)
_, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
scenes = json.loads(resolve_paths("clevr", "val", cfg)[2].read_text(encoding="utf-8"))["scenes"]
scenes_by_index = {s["image_index"]: s for s in scenes}
nodes = collect_extra_nodes(Path("outputs/clevr_spatialocc_10k/full"), scenes_by_index, sorted(by_image.keys())[:5], limit=3)
for n in nodes:
    from graphspar3d.benchmark.question_loader import image_folder_name
    folder = Path("outputs/clevr_spatialocc_10k/full") / image_folder_name(n.image_filename)
    data = _load_folder_data(folder)
    print(n.object_id, data is not None, data["rgb"] is not None if data else None)
    if data and data["rgb"] is not None:
        out = Path("outputs/extra_node_analysis/visualizations/debug.png")
        _save_visualization(n, data, out)
        print("saved", out.exists(), out.stat().st_size if out.exists() else 0)
