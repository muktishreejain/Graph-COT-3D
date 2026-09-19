#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np

r = json.loads(Path("outputs/extra_node_analysis/extra_node_analysis.json").read_text())
nodes = r["nodes"]
for key in ["depth_std", "max_containment_in_larger", "max_iou_with_larger", "compactness", "area_frac", "med_value", "med_saturation", "geometry_reliability"]:
    vals = [n["features"][key] for n in nodes]
    print(key, "p25", round(np.percentile(vals, 25), 4), "p50", round(np.percentile(vals, 50), 4), "p75", round(np.percentile(vals, 75), 4))
