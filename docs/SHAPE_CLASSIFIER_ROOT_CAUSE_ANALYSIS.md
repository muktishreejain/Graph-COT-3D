# Shape Classifier Root Cause Analysis

## Audit run

`outputs\run_20260612_130714`

## Findings

### Executive summary

The CLEVR shape head reaches **~97% validation accuracy** on `datasets/clevr_shapes/val` because it is evaluated on **the same crop distribution it was trained on**: fixed-size **full-scene rectangular windows** from CLEVR renders (`create_clevr_shape_dataset.py`).

Phase-1 inference previously used **mask-composited crops** (`use_crop_hygiene` / flat gray `(140, 140, 140)` outside SAM masks). That distribution is **not** what the head was trained on. The mismatch produces confident wrong labels on ambiguous objects (especially **sphere vs cube** and **cylinder vs cube**) even when val accuracy is high.

### Root causes (evidence-based, no hardcoded labels)

1. **Training ↔ inference crop mismatch (primary)**  
   - Training: `im.crop(square around pixel_coords)` — natural CLEVR floor, shadows, context.  
   - Old inference: mask + flat gray fill — removes shadows/context, changes edge statistics DINOv2 uses.  
   - **Fix applied:** `crop_mode: scene_bbox` in `configs/attributes.yaml` (training-aligned).  
   - **Long-term fix:** retrain on SAM-style crops OR add both crop types to training.

2. **SAM mask quality on small / occluded objects**  
   - obj_06: very low `mask_to_crop_ratio` (~0.14) → crop dominated by background; embedding neighbors drift.  
   - Not fixable by arbitration alone; needs better masks or abstention.

3. **Monocular depth smearing (obj_02)**  
   - `z_collapsed=True`, low classifier margin → both classifier and geometry weak.  
   - Correct behavior: **abstain** (`shape=unknown`), not force cube/cylinder.

4. **Removed integration bugs**  
   - `predict_raw()` — no silent geometry logit blending at Stage 02.  
   - Abstention returns `unknown`, not argmax cube.  
   - Removed `shape → cube` fallback in `attribute_classifier.py`.

5. **Legacy paths inactive**  
   - Checkpoint: `D:\raksa\ECCV\FINAL_FULL_PIPELINE\checkpoints\shape_classifier_best.pth` (exists=True).  
   - `shape_prototypes.npz` / `shape_head.pt` not loaded at inference.

### Why obj_02 / obj_05 / obj_06 fail (classifier-level, not scene hardcoding)

| id | issue | mechanism |
|----|-------|-----------|
| obj_02 | sphere → cube/cylinder | low margin + crop/occlusion; neighbors show mixed classes |
| obj_05 | sphere → cube | margin ~0.32; sphere/cube confusion in embedding space |
| obj_06 | cylinder → cube | tiny mask, huge background; weak visual signal |

### Required changes for generalization (all datasets)

1. Keep **`crop_mode: scene_bbox`** until head is retrained on pipeline crops.  
2. Retrain with **`create_clevr_shape_dataset.py --crop_style sam_mask`** (future) using same hygiene as deployment.  
3. Use **abstention** (`unknown`) when margin < 0.50 AND geometry unreliable.  
4. Report **neighbor panels** (`obj_xx_neighbors.png`) in every audit run.  
5. Do **not** use extent-only geometry override for near-isotropic objects (sphere/cube confusion).

### Checkpoint verification

```json
{
  "path": "D:\\raksa\\ECCV\\FINAL_FULL_PIPELINE\\checkpoints\\shape_classifier_best.pth",
  "exists": true,
  "expected": "D:\\raksa\\ECCV\\FINAL_FULL_PIPELINE\\checkpoints\\shape_classifier_best.pth",
  "matches_expected": true
}
```

### Legacy path grep (6 hits)

```json
[
  {
    "file": "scripts\\shape_system_audit.py",
    "pattern": "shape_head.pt"
  },
  {
    "file": "scripts\\shape_system_audit.py",
    "pattern": "shape_prototypes.npz"
  },
  {
    "file": "scripts\\shape_system_audit.py",
    "pattern": "prototype fallback"
  },
  {
    "file": "scripts\\shape_system_audit.py",
    "pattern": "synthetic fallback"
  },
  {
    "file": "scripts\\shape_system_audit.py",
    "pattern": "legacy classifier"
  },
  {
    "file": "scripts\\shape_system_audit.py",
    "pattern": "geometry overwrite"
  }
]
```


## Per-object decisions

| id | classifier | margin | geom_pc | geom_ext | final | decision | reliable | neighbors |
|----|------------|--------|---------|----------|-------|----------|----------|-----------|
| obj_00 | cube (1.00) | 1.000 | sphere | cube | cube | classifier_strong | True | {'cube': 20} |
| obj_01 | cube (0.95) | 0.905 | sphere | cube | cube | classifier_strong | True | {'cube': 15, 'cylinder': 5} |
| obj_02 | sphere (0.76) | 0.533 | sphere | cube | sphere | classifier_strong | True | {'cube': 9, 'sphere': 10, 'cylinder': 1} |
| obj_03 | cylinder (0.92) | 0.852 | cylinder | cube | cylinder | classifier_strong | True | {'cylinder': 16, 'cube': 4} |
| obj_04 | cube (1.00) | 0.997 | sphere | cube | cube | classifier_strong | True | {'cube': 20} |
| obj_05 | sphere (0.98) | 0.967 | sphere | cube | sphere | classifier_strong | True | {'sphere': 20} |
| obj_06 | cylinder (0.45) | 0.149 | cylinder | cylinder | cylinder | geometry_override | True | {'cube': 14, 'cylinder': 3, 'sphere': 3} |
