# checkpoints/

This folder holds the model weights. Git ignores everything in it except this README.

| File / folder | Model | How to obtain |
|---|---|---|
| `sam2/sam2.1_hiera_small.pt` | SAM 2.1 Hiera-Small | official SAM 2 release ([docs/installation.md](../docs/installation.md)) |
| `vggt/` | VGGT-1B (Hugging Face cache, revision `860abec7937da0a4c03c41d3c269c366e82abdf9`) | `huggingface-cli download facebook/VGGT-1B --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 --cache-dir checkpoints/vggt` |
| `dinov2_vitb14/` | DINOv2 ViT-B/14 (`facebook/dinov2-base`, revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`) | `huggingface-cli download facebook/dinov2-base --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415 --local-dir checkpoints/dinov2_vitb14` |
| `qwen/Qwen2.5-VL-3B/` (optional) | Qwen2.5-VL-3B-Instruct | `huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir checkpoints/qwen/Qwen2.5-VL-3B` |
| `shape_classifier_best.pth` | GraphSpaR3D shape head (linear, 768 → 3) | train it with [docs/training.md](../docs/training.md); the release download is pending |

**Shape head used in the paper.** The checkpoint behind the reported results scores 97.02%
accuracy on the CLEVR val shape crops, and the authors will publish it. Until then, training it
takes about 20 epochs of a linear head on frozen features
(`tools/train/train_shape_classifier.py`, seed 42). Note the model-selection caveat in
[docs/training.md](../docs/training.md).

No colour or material checkpoint is needed: colour uses HSV voting, and material is not used by
the benchmark.

Run `python tools/setup/validate_checkpoints.py` to see which checkpoints are found.
