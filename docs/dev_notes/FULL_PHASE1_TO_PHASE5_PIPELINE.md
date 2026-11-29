# Full Pipeline — Phase 1 through Phase 5 (Production Reference)

**No hardcoded labels.** All decisions from visual evidence, geometry, confidence, and scene-graph structure.

---

## Architecture

```
Image → SAM2 → Attributes (DINOv2) → VGGT → Lifting → Scene Graph
  → Reasoning → XAI → Counterfactuals → Qwen Validation
```

---

## Phase 1 — Object Discovery (SAM2)

| | |
|--|--|
| **Module** | `pipeline/stage01_masks.py`, `models/sam2_amg.py` |
| **Input** | RGB image |
| **Output** | `01_masks/masks.json`, masks, crops, overlay |
| **Models** | SAM2.1 Hiera Small |
| **Confidence** | `sam_score` per mask |
| **Failure modes** | No masks → empty scene; checkpoint missing |
| **Memory** | ~2–4 GB GPU |

---

## Phase 2 — Attributes

| | |
|--|--|
| **Module** | `pipeline/stage02_attributes.py` |
| **Input** | SAM masks + full image |
| **Output** | `02_attributes/attributes.json`, `shape_debug.json` |
| **Models** | DINOv2 ViT-B/14 + CLEVR shape head (`checkpoints/shape_classifier_best.pth`) |
| **Crop mode** | `scene_bbox` (training-aligned) — `configs/attributes.yaml` |
| **Confidence** | `shape_confidence`, `top2_margin`, per-attribute HSV/material |
| **Failure modes** | Missing checkpoint; crop empty |

### Shape arbitration (`perception/fusion.py` → `decide_shape`)

1. `margin >= 0.50` → `classifier_strong`
2. Weak classifier + reliable geometry + not `z_collapsed` → `geometry_override`
3. Both weak → `abstained_low_confidence`, `shape: unknown`

Stored in: `attributes.json`, `object_registry.json`, `final_objects.json`, scene graph nodes (`shape_source`, `shape_reliable`).

---

## Phase 3 — Geometry (VGGT)

| | |
|--|--|
| **Module** | `pipeline/stage03_vggt.py`, `pipeline/stage04_mask_projection.py` |
| **Input** | Image, masks |
| **Output** | `03_geometry/point_map.npz`, `objects_3d.json` |
| **Models** | VGGT-1B |
| **Confidence** | `geometry_reliability`, `num_points`, `depth_std` |
| **Failure modes** | **OSError 1455** (paging file / VRAM) — writes `run_failure.json` |
| **Memory** | ~6–8 GB GPU peak |

**Mitigation:** Close other GPU apps; increase Windows paging file; use existing run with `--skip_phase1`.

---

## Phase 4 — Object Lifting / Registry

| | |
|--|--|
| **Module** | `utils/object_registry.py`, `perception/apply.py` |
| **Output** | `04_object_registry/object_registry.json`, updated `attributes.json` |
| **Confidence** | Merged shape/color/material/size + existence |

---

## Phase 5 — Scene Graph

| | |
|--|--|
| **Module** | `pipeline/stage05_scene_graph.py`, `graph/scene_graph_builder.py` |
| **Output** | `05_scene_graph/scene_graph.json` |
| **Relations** | `behind`, `front_of`, `left_of`, `right_of`, `overlap`, `occluded_by` |
| **Confidence** | Per-node attribute confidence; per-edge relation confidence |

**Rebuild after attribute refresh:**
```powershell
python scripts/refresh_scene_graph.py --run_dir outputs/run_XXXXX
```

---

## Phase 6 — Reasoning

| | |
|--|--|
| **Module** | `reasoning/graph_reasoner.py`, `reasoning/query_parser.py`, `reasoning/graph_executor.py` |
| **Output** | `06_reasoning/reasoning_trace.json` |

### Relation queries (implemented)

- `what is behind X` → traverse outgoing `behind` edges from resolved anchor
- `what is in front of X` → `front_of`
- `what is left/right of X` → `left_of` / `right_of`
- `what overlaps X` / `what occludes X`

Trace includes `relation_traversal`: `query_object`, `query_relation`, `resolved_node`, `matched_edges`, `returned_nodes`.

---

## Phase 7 — XAI

| | |
|--|--|
| **Module** | `xai/subgraph_extractor.py`, `xai/visualization.py` |
| **Output** | `06_reasoning/evidence_subgraph.json`, `evidence_graph.png` |

---

## Phase 8 — Counterfactuals

| | |
|--|--|
| **Module** | `counterfactual/causal_validation.py` |
| **Output** | `07_counterfactual/counterfactual_report.json` |

---

## Phase 9 — Qwen Validation

| | |
|--|--|
| **Module** | `llm/answer_generator.py`, `llm/qwen_adapter.py` |
| **Output** | `09_qwen/final_answer.json`, `qwen_io.json` |

When Qwen unavailable:
```json
{
  "llm_used": false,
  "fallback_used": true,
  "failure_reason": "qwen_disabled_by_flag | qwen_unavailable | OSError ...",
  "graph_answer": "...",
  "llm_answer": null,
  "agreement_score": null
}
```

---

## Run artifacts

```
outputs/run_XXXXX/
├── 01_masks/ … 09_qwen/
├── final_objects.json
├── pipeline_summary.json
├── memory_report.json
├── confidence_calibration.json
├── run_summary.json
└── run_failure.json          # only on crash
```

---

## Commands

```powershell
conda activate final_full_pipeline
cd <repository-root>

# Full pipeline (needs ~8GB+ free VRAM for VGGT)
python main.py --image data/test.png --device cuda

# Phases 2–5 on existing run
python scripts/run_full_pipeline.py --run_dir outputs/run_XXXXX --skip_phase1 --question "what is behind large purple cube"

# Shape + scene graph refresh
python scripts/refresh_stage02.py --run_dir outputs/run_XXXXX --crop_mode scene_bbox
python scripts/reapply_perception.py --run_dir outputs/run_XXXXX
python scripts/refresh_scene_graph.py --run_dir outputs/run_XXXXX

# Audits
python scripts/shape_system_audit.py --run_dir outputs/run_XXXXX --skip_eval
python evaluate_clevr_pipeline.py --run_dir outputs/run_XXXXX
```

---

## CLEVR evaluation

`evaluate_clevr_pipeline.py` → `results/clevr_evaluation/metrics.json`

Batch eval over CLEVR val scenes (extend with per-scene pipeline runs).

---

## Known limitations (honest findings, not bugs to hack)

1. **Training ↔ inference crops** — use `scene_bbox`; retrain on SAM crops for deployment parity.
2. **Monocular depth** — small/occluded objects may abstain (`shape: unknown`).
3. **Qwen / VGGT memory** — Windows paging file must be large enough; use `--no_qwen` or `--skip_phase1`.
4. **Softmax ≠ calibrated probability** — use ECE from `confidence_calibration.json` / CLEVR eval.

See also: `docs/dev_notes/SHAPE_CLASSIFIER_ROOT_CAUSE_ANALYSIS.md`, `docs/dev_notes/SHAPE_SYSTEM_AUDIT.md`.
