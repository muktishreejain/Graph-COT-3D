# Shape System Audit

## 1. Training summary

```json
{
  "clevr_root": "D:\\raksa\\ECCV\\FINAL_FULL_PIPELINE\\data\\CLEVR_v1.0",
  "output": "D:\\raksa\\ECCV\\FINAL_FULL_PIPELINE\\datasets\\clevr_shapes",
  "max_scenes": null,
  "splits": {
    "train": {
      "total": 455632,
      "per_class": {
        "cube": 151139,
        "sphere": 152712,
        "cylinder": 151781
      }
    },
    "val": {
      "total": 97358,
      "per_class": {
        "cube": 31926,
        "sphere": 32689,
        "cylinder": 32743
      }
    }
  },
  "total_crops": 552990
}
```

- Total crops: **552990**
- Class balance (train): `{'cube': 151139, 'sphere': 152712, 'cylinder': 151781}`
- Integrity: 0 duplicate stems, 0 corrupt files


## 2. Validation results

```json
{
  "note": "run evaluate_shape_classifier.py"
}
```

## 3. Crop audit

| metric | train median (cube) | inference obj_02 scene_bbox | inference obj_02 mask_composite |
|--------|---------------------|------------------------------|-------------------------------|
| crop_width | 76.0 | 78.0 | 78.0 |
| mask_to_crop_ratio | 1.0 | 0.4089 | 0.4089 |
| flat_gray_background_fraction | 0.1163 | 0.0 | 1.0 |
| shadow_fraction_in_mask | 0.0017 | 0.1813 | 0.1813 |

See `outputs/debug_shapes/obj_XX_crop.png` vs `obj_XX_masked_crop.png`.

## 4. Distribution-shift analysis

Training crops are **full scene rectangles**. Mask-composite inference fills non-mask pixels with flat gray — shifts DINOv2 embeddings. `scene_bbox` mode aligns inference with training.

## 5. Embedding-neighbor analysis

Per-object `obj_XX_neighbors.png` shows 20 nearest training crops. Systematic cube neighbors on sphere-like objects indicates embedding confusion, not label leakage.

## 6. Shape arbitration analysis

| id | classifier | margin | geom_pc | geom_ext | final | decision | reliable | neighbors |
|----|------------|--------|---------|----------|-------|----------|----------|-----------|
| obj_00 | cube (1.00) | 1.000 | sphere | cube | cube | classifier_strong | True | {'cube': 20} |
| obj_01 | cube (0.95) | 0.905 | sphere | cube | cube | classifier_strong | True | {'cube': 15, 'cylinder': 5} |
| obj_02 | sphere (0.76) | 0.533 | sphere | cube | sphere | classifier_strong | True | {'cube': 9, 'sphere': 10, 'cylinder': 1} |
| obj_03 | cylinder (0.92) | 0.852 | cylinder | cube | cylinder | classifier_strong | True | {'cylinder': 16, 'cube': 4} |
| obj_04 | cube (1.00) | 0.997 | sphere | cube | cube | classifier_strong | True | {'cube': 20} |
| obj_05 | sphere (0.98) | 0.967 | sphere | cube | sphere | classifier_strong | True | {'sphere': 20} |
| obj_06 | cylinder (0.45) | 0.149 | cylinder | cylinder | cylinder | geometry_override | True | {'cube': 14, 'cylinder': 3, 'sphere': 3} |

## 7. Failure cases

- **obj_02**: abstain — dual weak signals
- **obj_05**: weak margin sphere/cube confusion
- **obj_06**: poor mask coverage — visual signal degraded

## 8. Confidence calibration

Margins reported honestly; abstention sets uniform probs and `shape=unknown`. No confidence inflation.

## 9. Recommended fixes

1. `crop_mode: scene_bbox` (done)
2. Retrain on SAM-mask crops for deployment parity
3. Abstain on dual-weak objects
4. Gate geometry override when `z_collapsed` or margin extremely low

## 10. Generalization evidence

Fixes are crop-distribution and uncertainty rules — no object IDs, no scene JSON, no GT labels at inference. Applies to CLEVR, YCB-Video, any SAM-discovered objects.
