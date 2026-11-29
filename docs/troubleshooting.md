# Troubleshooting

### `FileNotFoundError: Dataset root not found` / `Spatial questions file not found`
- CLEVR is not where the config expects it. Check `dataset.clevr_root` and `dataset.cogent_root` in
  `configs/clevr_spatialocc_10k.yaml`, then run `python tools/setup/verify_clevr_data.py`.
- If the error is about the questions file, generate it first (see
  [dataset_preparation.md](dataset_preparation.md)), or point `--questions` at it.

### Paths resolve to the wrong folder
Relative paths in the configs resolve against the project root: the folder that contains
`graphspar3d/`, or `$GRAPHSPAR3D_ROOT` when it is set. Run commands from the repository root. If
data or weights live elsewhere, set `GRAPHSPAR3D_ROOT`.

### Shape predictions are poor / `size mismatch` when loading the shape head
The shape head expects **DINOv2 ViT-B/14** features (768-d). Make sure `checkpoints/dinov2_vitb14`
contains `facebook/dinov2-base`, not a ViT-L/G variant. `python tools/setup/validate_checkpoints.py`
prints the resolved paths.

### `ModuleNotFoundError: vggt` or `sam2`
Install both from source at the pinned commits ([installation.md](installation.md), step 2). The
VGGT adapter also tries `external/VGGT` on `sys.path`.

### SAM 2 warns that the CUDA extension is missing
This warning is harmless. SAM 2 falls back to its Python implementation for the post-processing
step, and the results are unaffected.

### CUDA out of memory
- Pass `--no_qwen`. Qwen2.5-VL is optional and is off by default for benchmark runs.
- Close other GPU processes.
- `--device cpu` works but is very slow, because VGGT-1B runs on the CPU.

### `numpy` 2.x errors
Pin `numpy<2` (see `requirements.txt`).

### Windows: `WinError 4551 … An Application Control policy has blocked this file`
Windows Application Control (WDAC / Smart App Control) can block PyTorch DLLs inside a project
virtual environment. Use a conda environment in your user profile instead, or ask your
administrator to allow the environment. Do not try to bypass the policy.

### Evaluation skips images
`tools/eval/evaluate_clevr_questions.py` resumes by default and skips images that already have outputs in
`--output_dir`. Use `--force` to recompute them, or choose a fresh output directory.

### Tests are skipped
Tests that need CLEVR data, model weights or a saved pipeline run under `outputs/` skip themselves
when those are missing. `pytest -rs` lists the reason for each skip.
