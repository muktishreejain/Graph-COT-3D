# Training

GraphSpaR3D has **one trained component**: a linear shape head (cube / sphere / cylinder) on frozen
DINOv2 ViT-B/14 features. The other models are used frozen:

- SAM 2.1 Hiera-S
- VGGT-1B
- DINOv2
- Qwen2.5-VL-3B

Scene-graph construction, symbolic reasoning, counterfactual validation and Graph-CoT generation
are deterministic and have no learned parameters.

There is no meta-learning, few-shot adaptation, or end-to-end training of the reasoning modules.

## 1. Build the shape-crop dataset

```bash
python tools/train/create_clevr_shape_dataset.py
```

This reads `data/CLEVR_v1.0/scenes/CLEVR_{train,val}_scenes.json` and the matching images. It cuts a
square crop around each object's `pixel_coords`, with a half side of 38 px for small objects and
62 px for large ones (×1.05 for cylinders). The crops are written to:

```
datasets/clevr_shapes/
├── train/{cube,sphere,cylinder}/*.png    # 455,632 crops from CLEVR train scenes
├── val/{cube,sphere,cylinder}/*.png      #  97,358 crops from CLEVR val scenes
└── dataset_stats.json                    # counts (tracked in git)
```

The crop folders take about 550K files and are git-ignored.

## 2. Train the head

```bash
python tools/train/train_shape_classifier.py \
    --data_dir datasets/clevr_shapes --output_dir checkpoints \
    --epochs 20 --batch_size 64 --lr 1e-4 --seed 42 --device cuda
```

| Setting | Value |
|---|---|
| Backbone | `facebook/dinov2-base` (ViT-B/14), frozen |
| Head | linear, 768 → 3 (`graphspar3d/musep/models/shape_training.py`) |
| Augmentation | brightness jitter in [0.85, 1.15] (`shape_training.py`) |
| Optimiser | AdamW on the head parameters only, lr 1e-4, batch 64, 20 epochs |
| Seed | 42 (`torch.manual_seed`, `np.random.seed`) |
| Model selection | epoch with the highest accuracy on `datasets/clevr_shapes/val` |

Outputs, all in `checkpoints/`:

- `shape_classifier_best.pth`
- `training_history.json`
- `training_curves.png`
- `confusion_matrix.png`

> **Model-selection caveat.** `datasets/clevr_shapes/val` contains crops from all 15,000 CLEVR
> val scenes. Those include the 500 images of the CLEVR split of CLEVR-SpatialOcc-10K. The head
> is never trained on those crops, but its epoch is selected using them. The CLEVR-CoGenT split
> (Val-B) is not affected. A clean re-run that excludes the benchmark scenes from selection has not
> been done.

## 3. Evaluate the head

```bash
python tools/train/evaluate_shape_classifier.py \
    --checkpoint checkpoints/shape_classifier_best.pth --output checkpoints/eval_report.json
```

The checkpoint used for the paper scores **97.02%** crop accuracy on the 97,358 val crops
(per-class F1: cube 0.969, sphere 0.976, cylinder 0.966). On the benchmark, shape accuracy is
measured on SAM 2.1 masks rather than ideal crops; it is reported in the paper's MuseP table.

To classify a single crop:

```bash
python tools/train/test_shape_classifier.py --help
```

## 4. Calibrated thresholds (no training)

Two geometry thresholds were calibrated from CLEVR's nominal object geometry rather than from
validation labels. Their values are stored in the configs:

| Script | Output |
|---|---|
| `tools/train/calibrate_shape_geometry_thresholds.py` | `configs/shape_geometry_thresholds.json` (extent-based shape override) |
| `tools/train/calibrate_size_boundary.py` | `size_estimation.size_boundary` in `configs/clevr_spatialocc_10k.yaml` |

The perception filter thresholds (`background_filter`, `phantom_filter`, `dedup`) in
`configs/clevr_spatialocc_10k.yaml` were tuned during development. The tuning scripts are kept in
`experiments/analysis/tune_*.py`.

## Colour and material

The paper's colour attribute uses **HSV voting**. No trained colour checkpoint exists:
`graphspar3d/musep/models/color_classifier.py` falls back to HSV whenever
`checkpoints/color_classifier_best.pth` is missing, and that fallback produced every reported
result. Material is not used by the benchmark questions.
