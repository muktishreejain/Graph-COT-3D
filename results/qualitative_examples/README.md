# Qualitative Scene Graph Examples

> The per-image diagrams in `graphs/` are not tracked in git because they are large. Regenerate
> them, together with this table, after a CLEVR-SpatialOcc-10K evaluation run:
> `python tools/paper/generate_qualitative_examples.py --root outputs/clevr_spatialocc_10k/full --n 25 --output-dir results/qualitative_examples`.
> The combined panel is tracked as `qualitative_panel.png`.

25 images sampled at even percentile intervals of the fidelity distribution (not cherry-picked). Dataset-wide correlation between fidelity and GED across all 500 images: **r = -0.153** (weak) -- these examples illustrate individual cases, not a strong universal trend.

| Image | GT Graph | Predicted Graph | Fidelity | GED | Predicted Answer | Ground Truth |
|---|---|---|---|---|---|---|
| image_000002 | ![gt](graphs/image_000002_gt.png) | ![pred](graphs/image_000002_pred.png) | 100.0% | 0 | 6 | 6 |
| image_000162 | ![gt](graphs/image_000162_gt.png) | ![pred](graphs/image_000162_pred.png) | 100.0% | 0 | 0 | 0 |
| image_000315 | ![gt](graphs/image_000315_gt.png) | ![pred](graphs/image_000315_pred.png) | 100.0% | 0 | 1 | 1 |
| image_000410 | ![gt](graphs/image_000410_gt.png) | ![pred](graphs/image_000410_pred.png) | 100.0% | 0 | 0 | 0 |
| image_000146 | ![gt](graphs/image_000146_gt.png) | ![pred](graphs/image_000146_pred.png) | 100.0% | 2 | 5 | 5 |
| image_000472 | ![gt](graphs/image_000472_gt.png) | ![pred](graphs/image_000472_pred.png) | 100.0% | 10 | 1 | 1 |
| image_000172 | ![gt](graphs/image_000172_gt.png) | ![pred](graphs/image_000172_pred.png) | 100.0% | 26 | 1 | 1 |
| image_000004 | ![gt](graphs/image_000004_gt.png) | ![pred](graphs/image_000004_pred.png) | 95.0% | 12 | 1 | 1 |
| image_000024 | ![gt](graphs/image_000024_gt.png) | ![pred](graphs/image_000024_pred.png) | 90.0% | 3 | 4 | 3 |
| image_000059 | ![gt](graphs/image_000059_gt.png) | ![pred](graphs/image_000059_pred.png) | 90.0% | 17 | 0 | 0 |
| image_000191 | ![gt](graphs/image_000191_gt.png) | ![pred](graphs/image_000191_pred.png) | 90.0% | 39 | 8 | 7 |
| image_000330 | ![gt](graphs/image_000330_gt.png) | ![pred](graphs/image_000330_pred.png) | 85.0% | 7 | 5 | 5 |
| image_000345 | ![gt](graphs/image_000345_gt.png) | ![pred](graphs/image_000345_pred.png) | 85.0% | 28 | 4 | 3 |
| image_000072 | ![gt](graphs/image_000072_gt.png) | ![pred](graphs/image_000072_pred.png) | 80.0% | 5 | 1 | 1 |
| image_000482 | ![gt](graphs/image_000482_gt.png) | ![pred](graphs/image_000482_pred.png) | 80.0% | 16 | 6 | 5 |
| image_000430 | ![gt](graphs/image_000430_gt.png) | ![pred](graphs/image_000430_pred.png) | 80.0% | 30 | 1 | 1 |
| image_000210 | ![gt](graphs/image_000210_gt.png) | ![pred](graphs/image_000210_pred.png) | 75.0% | 5 | 2 | 1 |
| image_000333 | ![gt](graphs/image_000333_gt.png) | ![pred](graphs/image_000333_pred.png) | 75.0% | 20 | 1 | 1 |
| image_000077 | ![gt](graphs/image_000077_gt.png) | ![pred](graphs/image_000077_pred.png) | 75.0% | 60 | 7 | 7 |
| image_000032 | ![gt](graphs/image_000032_gt.png) | ![pred](graphs/image_000032_pred.png) | 70.0% | 14 | 7 | 6 |
| image_000495 | ![gt](graphs/image_000495_gt.png) | ![pred](graphs/image_000495_pred.png) | 65.0% | 6 | 4 | 3 |
| image_000132 | ![gt](graphs/image_000132_gt.png) | ![pred](graphs/image_000132_pred.png) | 60.0% | 9 | 4 | 3 |
| image_000214 | ![gt](graphs/image_000214_gt.png) | ![pred](graphs/image_000214_pred.png) | 55.0% | 12 | 3 | 2 |
| image_000136 | ![gt](graphs/image_000136_gt.png) | ![pred](graphs/image_000136_pred.png) | 35.0% | 9 | 3 | 2 |
| image_000101 F | ![gt](graphs/image_000101_F_gt.png) | ![pred](graphs/image_000101_F_pred.png) | 5.0% | 11 | 0 | 2 |