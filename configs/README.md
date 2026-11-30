# configs/

| File | Read by | Contents |
|---|---|---|
| `default.yaml` | pipeline (merged) | experiment-wide defaults |
| `models.yaml` | pipeline (merged) | SAM 2.1 / VGGT / DINOv2 / Qwen paths and options |
| `clevr.yaml` | pipeline (merged), benchmark tools (default `--config`) | CLEVR vocabulary and dataset paths |
| `pipeline.yaml` | pipeline (merged) | stage parameters: `stage01_masks`, `small_object`, `depth_split`, `dedup`, `size_estimation`, `visibility`, `occlusion`, `scene_graph`, `stage05_scene_graph`, … |
| `attributes.yaml` | pipeline (merged) | attribute backends (DINOv2 shape head, HSV colour) |
| `phase2_5.yaml` | pipeline (merged) | reasoning, counterfactual, Graph-CoT and Qwen phase options |
| `clevr_spatialocc_10k.yaml` | benchmark tools via `--config` | CLEVR-SpatialOcc-10K: dataset paths, splits, the question budget, output locations, and the filter settings used by the replay and ablation tools |
| `shape_geometry_thresholds.json` | `graphspar3d/musep/perception/shape_thresholds.py` | calibrated geometry thresholds for the shape override |

## Precedence

The end-to-end pipeline calls `graphspar3d.pipeline_io.config.load_merged_config()`. It loads
`default`, `models`, `clevr`, `pipeline`, `attributes` and `phase2_5`, in that order; later files
override earlier ones at the top-level key. Any parameter that is not set in these files takes the
default value in the code. **This merged configuration is what produced the paper's results.**

`clevr_spatialocc_10k.yaml` is **not** merged into the pipeline configuration. Its header explains
which of its sections are informational. In particular, its `stage01_masks` and `small_object`
sections belong to a development experiment and differ from the values in `pipeline.yaml` that the
paper used.

Relative paths in any config resolve against the project root (see `graphspar3d/paths.py`).
