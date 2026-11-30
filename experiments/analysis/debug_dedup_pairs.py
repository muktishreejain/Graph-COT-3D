#!/usr/bin/env python3
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.musep.perception.dedup import GraphAwareDedupConfig, _pair_is_duplicate
from graphspar3d.utils.spatial_relations import load_masks_for_objects

folder = Path("outputs/clevr_spatialocc_10k/full/image_000294")
cfg = GraphAwareDedupConfig()
geom = json.loads((folder/"03_geometry/objects_3d.json").read_text())["objects"]
attrs = {a["id"]: a for a in json.loads((folder/"02_attributes/attributes.json").read_text())["objects"]}
masks_j = json.loads((folder/"01_masks/masks.json").read_text())
masks = load_masks_for_objects(masks_j["masks"], folder/"01_masks", tuple(masks_j["image_size"]))
ids = list(geom.keys())
hits = 0
same_label = 0
for i, a in enumerate(ids):
    for b in ids[i+1:]:
        ca = attrs[a].get("color"); cb = attrs[b].get("color")
        sa = attrs[a].get("shape"); sb = attrs[b].get("shape")
        if ca == cb and sa == sb:
            same_label += 1
        ok, meta = _pair_is_duplicate(a, b, objects_3d=geom, attr_by_id=attrs, object_masks=masks, cfg=cfg)
        if ok:
            hits += 1
            print(a, b, meta)
print("duplicate_pairs", hits, "same_label_pairs", same_label, "nodes", len(ids))
