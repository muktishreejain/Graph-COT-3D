# Checkpoints

Place weights under `checkpoints/` (not tracked in git).

| Model | Path | Source |
|-------|------|--------|
| SAM 2.1 Hiera-S | `checkpoints/sam2/sam2.1_hiera_small.pt` | [facebook/sam2.1-hiera-small](https://huggingface.co/facebook/sam2.1-hiera-small) |
| DINOv2 base | `models/checkpoints/dinov2/` | `python scripts/setup/setup_dinov2_checkpoint.py` |
| VGGT-1B | `checkpoints/vggt/` | [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) |
| Shape classifier | `checkpoints/shape_classifier_best.pth` | Train: `python train_shape_classifier.py` |
| Color classifier | `checkpoints/color_classifier_best.pth` | Optional |
| Material classifier | `checkpoints/material_classifier_best.pth` | Optional |
| Qwen2.5-VL-3B | `checkpoints/qwen/Qwen2.5-VL-3B/` | [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |

Validate:

```powershell
python scripts/setup/validate_checkpoints.py
```
