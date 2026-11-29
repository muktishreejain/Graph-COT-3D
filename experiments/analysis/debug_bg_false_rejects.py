#!/usr/bin/env python3
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graphspar3d.benchmark.analysis.background_filter_tuning import collect_labeled_samples
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.background_filter import BackgroundFilterConfig, is_background_fragment

cfg = load_clevr_config("configs/clevr_spatialocc_10k.yaml")
_, by, _ = load_filtered_spatial_questions(resolve_spatial_questions_path(cfg), "clevr", "val")
scenes = {s["image_index"]: s for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]}
samples, _ = collect_labeled_samples(Path("outputs/clevr_spatialocc_10k/full"), scenes, sorted(by.keys()))
bf = BackgroundFilterConfig(min_area_frac=0.25, max_geometry_reliability=0.35)
wrong = []
for s in samples:
    if not s["is_true_object"]:
        continue
    feat = {k: s[k] for k in ("area_frac","bbox_coverage","geometry_reliability","depth_std","compactness","cy_norm","touches_bottom","object_id") if k in s}
    ok, reason = is_background_fragment(feat, bf)
    if ok:
        wrong.append({**feat, "reason": reason, "image": s["image_filename"]})
print("wrong", len(wrong))
for w in wrong[:10]:
    print(w)
