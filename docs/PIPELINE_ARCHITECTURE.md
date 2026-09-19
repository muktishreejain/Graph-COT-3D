# FINAL_FULL_PIPELINE — Architecture Reference

Single source of truth for the CLEVR-style neuro-symbolic 3D VQA perception stack (SAM2 → DINOv2 attributes → VGGT lifting → scene graph → downstream reasoning).

**Last updated:** 2026-06-12  
**Verified run:** `outputs/run_20260612_130714` (perception re-applied with ordered arbitration)

---

## 1. High-level flow

```mermaid
flowchart LR
    IMG[Input image] --> S1[Stage 01 SAM2 AMG]
    S1 --> S2[Stage 02 Attributes]
    S2 --> S3[Stage 03 VGGT]
    S3 --> S4[Stage 04 Mask projection]
    S4 --> PR[Perception refinement]
    PR --> REG[Object registry]
    REG --> SG[Scene graph]
    SG --> DOWN[Reasoning / XAI / Qwen — optional]
```

| Stage | Module | Output |
|-------|--------|--------|
| 01 | `pipeline/stage01_masks.py` | `01_masks/masks.json`, crops, overlay |
| 02 | `pipeline/stage02_attributes.py` | `02_attributes/attributes.json`, `shape_debug.json` |
| 03–04 | `stage03_vggt.py` + `stage04_mask_projection.py` | `03_geometry/point_map.npz`, `objects_3d.json` |
| — | `perception/apply.py` | Refined shapes in `attributes.json` |
| 04 | `utils/object_registry.py` | `04_object_registry/object_registry.json` |
| 05 | `pipeline/stage05_scene_graph.py` | `05_scene_graph/scene_graph.json` |

Entry point: `python main.py --image data/test.png --device cuda`

---

## 2. Stage 02 — Attributes

**Backbone:** DINOv2 (`models/dinov2_encoder.py`)  
**Shape head:** CLEVR-trained classifier (`models/shape_classifier.py` → `checkpoints/shape_classifier_best.pth`, ~97% val accuracy)

**Crop extraction** (`perception/crop_hygiene.py`, `configs/attributes.yaml`):

- **`crop_mode: scene_bbox`** (default): training-aligned square window from full scene — matches `create_clevr_shape_dataset.py`.
- **`crop_mode: mask_composite`**: flat CLEVR gray `(140,140,140)` outside SAM mask — fixes black SAM bg but **shifts distribution** away from training; use only if head is retrained on such crops.
- Stage 02 never uses raw black-background SAM PNG crops when mask files exist.

Config: `configs/attributes.yaml`, `configs/models.yaml`

---

## 3. Stage 03–04 — Geometry

**VGGT** (`models/vggt_adapter.py`) produces dense `point_map.npz`.  
**Mask projection** lifts each SAM mask to 3D: centroid, axis-aligned `extent`, `geometry_reliability`, `num_points`, `depth_std`.

Key fields used by perception:

```python
extent: [ex, ey, ez]          # axis-aligned bbox half-sizes
geometry_reliability: float    # 0–1, from point density / depth consistency
```

---

## 4. Perception — Ordered shape arbitration

**Replaces removed heuristics:** `fusion_only_on_agreement`, `extent_cylinder_override`, probability blending, point-count abstention.

### 4.1 `decide_shape()` — `perception/fusion.py`

```python
def decide_shape(
    clf_probs: Dict[str, float],
    extent: Sequence[float],
    geometry_reliability: float,
    thresholds: ShapeGeometryThresholds | None = None,
) -> Tuple[str, float, bool, str, Dict[str, float], dict]:
    ...
```

**Priority order:**

1. **`margin >= 0.50`** → `classifier_strong` (trust DINOv2, ignore geometry disagreement)
2. **`margin < 0.50` AND `geom_reliability >= 0.85` AND NOT `z_collapsed`** → `geometry_override` via `shape_from_extent(z_xy)`
3. **Else** → `abstained_low_confidence`, `shape_reliable=False` (honest low confidence, no forced label)

Where:

```text
margin = top1(clf_probs) - top2(clf_probs)
z_xy   = extent[2] / ((extent[0] + extent[1]) / 2 + 1e-6)
z_collapsed = extent[2] is squashed (≤ min in-plane) AND z_xy < z_collapsed_max
```

### 4.2 Joint reliability gate

```python
shape_reliable = (margin >= 0.20) or (
    margin >= 0.12 and geometry_reliability >= 0.85 and not z_collapsed
)
```

Weak classifier + clean geometry can still be reliable (obj_06). Weak on both axes → unreliable (obj_02).

### 4.3 Calibrated thresholds — `configs/shape_geometry_thresholds.json`

Calibrated from CLEVR GT nominal sizes + Monte Carlo rotations (`scripts/calibrate_shape_geometry_thresholds.py`):

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `z_collapsed_max` | 0.42 | Depth-smear guard (midpoint healthy vs synthetic smear) |
| `cylinder_min_z_xy` | 1.15 | Elongated depth axis → cylinder |
| `sphere_z_xy_min/max` | 0.92 / 1.10 | Near-isotropic band → sphere |
| `strong_classifier_margin` | 0.50 | Branch 1 cutoff |

Re-calibrate: `python scripts/calibrate_shape_geometry_thresholds.py`

### 4.4 Regression test (`outputs/debug_shapes/shape_regression.json`)

| Object | Shape | Decision | `shape_reliable` | Notes |
|--------|-------|----------|------------------|-------|
| obj_06 | cylinder | geometry_override | true | **Bug fix** — was blocked by old fusion |
| obj_02 | cube | abstained_low_confidence | false | **Monocular limit** — do not force |
| obj_00/01/04 | cube | classifier_strong | true | Unchanged |
| obj_05 | cube | geometry_override | true | Margin 0.32 < 0.50; shape stays cube |

---

## 5. Perception module layout

```
perception/
├── apply.py              # apply_perception_refinement() — wired in main.py after lifting
├── fusion.py             # decide_shape(), compute_shape_reliable()
├── extent_utils.py       # z_xy_axis_ratio, is_z_collapsed, shape_from_extent
├── shape_thresholds.py   # ShapeGeometryThresholds, calibration
├── crop_hygiene.py       # CLEVR-gray square crops
├── geometry_shape.py     # Point-cloud shape features (hint / audit)
├── size_estimator.py     # Size confidence from volume clustering
└── pointcloud.py         # Mask → 3D points
```

Config (`configs/default.yaml` → `perception:`):

```yaml
perception:
  use_geometry_shape: true
  use_size_estimator: true
  use_sam_score_in_uncertainty: true
```

---

## 6. Shape classifier training

| Script | Purpose |
|--------|---------|
| `scripts/create_clevr_shape_dataset.py` | Build `datasets/clevr_shapes/` from CLEVR |
| `train_shape_classifier.py` | Train DINOv2 + linear head |
| `evaluate_shape_classifier.py` | Val accuracy |
| `test_shape_classifier.py` | Single-image smoke test |
| `models/shape_training.py` | Shared training code |

Checkpoint: `checkpoints/shape_classifier_best.pth`  
Inference only — prototype head (`shape_head.pt`, `shape_prototypes.npz`) removed.

---

## 7. Output layout (`pipeline_io/output_manager.py`)

```
outputs/run_YYYYMMDD_HHMMSS/
├── 01_masks/
├── 02_attributes/        # attributes.json, shape_debug.json
├── 03_geometry/          # point_map.npz, objects_3d.json
├── 04_object_registry/
├── 05_scene_graph/
├── run_summary.json
└── (optional downstream: 06_reasoning, 07_xai, 08_graph_cot, …)
```

`viz.mode: minimal` in `configs/default.yaml` gates heavy plots.

---

## 8. Audit & debug scripts

| Script | Output |
|--------|--------|
| `scripts/shape_inference_audit.py` | `outputs/debug_shapes/SHAPE_AUDIT.md`, `shape_regression.json` |
| `scripts/reapply_perception.py` | Re-run arbitration on existing run (no VGGT reload) |
| `scripts/calibrate_shape_geometry_thresholds.py` | `configs/shape_geometry_thresholds.json` |
| `scripts/run_full_pipeline.py` | End-to-end with optional Qwen VQA |

```powershell
conda activate final_full_pipeline
python main.py --image data/test.png --device cuda
python scripts/reapply_perception.py --run_dir outputs/run_<id>   # if VGGT step fails
python scripts/shape_inference_audit.py --run_dir outputs/run_<id>
```

---

## 9. Design principles (paper-facing)

1. **obj_06 = bug** — conflicting fusion rules blocked correct geometry override; fixed by ordered arbitration.
2. **obj_02 = finding** — depth-smeared extent, coin-flip classifier, partial visibility; abstention is honest.
3. **No fourth heuristic** — classifier is fine; failures are small/occluded monocular cases.
4. **Calibrated thresholds** — extent cutoffs come from CLEVR GT distributions, not hand-picked magic numbers.

---

## 10. Downstream (not in `main.py` core)

Optional stages invoked via `scripts/run_full_pipeline.py`:

- Probabilistic scene graph / uncertainty (`uncertainty/`)
- Neuro-symbolic reasoning (`reasoning/`)
- Counterfactuals, graph-CoT, Qwen VQA

Phases 6–8 (dataset adapters, eval harness, `src/run.py`) remain planned.

---

## 11. Key configs

| File | Role |
|------|------|
| `configs/default.yaml` | Perception, viz, experiment |
| `configs/attributes.yaml` | DINOv2 paths, crop hygiene, shape checkpoint |
| `configs/models.yaml` | SAM2, VGGT, DINOv2 checkpoint paths |
| `configs/pipeline.yaml` | Stage thresholds |
| `configs/shape_geometry_thresholds.json` | Calibrated extent arbitration |

---

## 12. Environment

```text
conda env: final_full_pipeline
GPU: CUDA (RTX 4060-class tested)
CLEVR: data/CLEVR_v1.0/
Test image: data/test.png
```

Offline mode validates local checkpoints before run (`utils/offline_env.py`, `utils/checkpoint_paths.py`).
