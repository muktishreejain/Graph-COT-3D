"""Rebuild scene graph + registry from updated attributes (after Stage 02 / perception)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph
from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.utils.object_registry import build_object_registry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    args = parser.parse_args()

    run = args.run_dir.resolve()
    mgr = OutputManager(run)
    masks = json.loads(mgr.masks_json.read_text(encoding="utf-8"))
    image_path = Path(masks["image_path"])
    attrs = json.loads(mgr.attributes_json.read_text(encoding="utf-8"))["objects"]

    # Sync 3D object labels
    obj3d = json.loads(mgr.objects_3d_json.read_text(encoding="utf-8"))
    by_id = {a["id"]: a for a in attrs}
    for oid, od in obj3d["objects"].items():
        if oid in by_id:
            od["label"] = by_id[oid]["object_name"]
    mgr.write_json(obj3d, mgr.objects_3d_json)

    Stage05SceneGraph().run(
        objects_3d_json_path=mgr.objects_3d_json,
        masks_dir=mgr.masks_dir,
        output_dir=mgr.scene_graph_dir,
        image_path=image_path,
        attributes_json_path=mgr.attributes_json,
    )

    registry = build_object_registry(
        obj3d["objects"], attrs, {m["id"]: m for m in masks["masks"]},
    )
    mgr.write_json(registry, mgr.object_registry_json)
    print(f"Rebuilt {mgr.scene_graph_json}")


if __name__ == "__main__":
    main()
