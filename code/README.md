# Source Code Layout

All importable Python packages live under `code/`.
Entry scripts call `import bootstrap` to add this folder to `sys.path`.

## Paper pipeline (stages 01–09)

| Stage | Packages |
|-------|----------|
| 01 Masks | `pipeline/stage01_masks.py`, `models/sam2_amg.py` |
| 02 Attributes | `pipeline/stage02_attributes.py`, `models/*_classifier.py` |
| 03 Geometry | `pipeline/stage03_vggt.py`, `models/vggt_adapter.py` |
| 04 Lifting | `pipeline/stage04_mask_projection.py` |
| 05 Scene graph | `pipeline/stage05_scene_graph.py`, `graph/` |
| 06 Reasoning | `reasoning/graph_reasoner.py` |
| 07 Counterfactual | `counterfactual/` |
| 08 Graph-CoT | `reasoning/graph_cot.py` |
| 09 Qwen verify | `llm/` (optional) |

## Package index

- **`clevr/`** — CLEVR / CoGenT evaluation harness, metrics, Graph-CoT explainability.
- **`core/`** — Scene graph I/O, reproducibility utilities.
- **`counterfactual/`** — Causal visibility tests and scene mutations (Phase 07).
- **`datasets/`** — CLEVR dataset loaders for classifier training.
- **`graph/`** — Scene graph construction, spatial relations, probabilistic edges.
- **`llm/`** — Qwen2.5-VL loader — verification only; never changes symbolic answers.
- **`models/`** — Model adapters: SAM 2.1, DINOv2, VGGT, attribute classifiers.
- **`perception/`** — Mask refinement, deduplication, phantom/background filters, shape fusion.
- **`pipeline/`** — Stages 01–05: masks → attributes → geometry → lifting → scene graph.
- **`pipeline_io/`** — Config merge, output directories, run schemas.
- **`reasoning/`** — Query parser, symbolic executor, spatial programs, Graph-CoT traces.
- **`uncertainty/`** — Relation confidence and calibration.
- **`utils/`** — Checkpoints, spatial math, GPU memory, offline HuggingFace mode.
- **`visualization/`** — 2D scene graph rendering.
- **`xai/`** — Evidence subgraph extraction and fidelity metrics.
