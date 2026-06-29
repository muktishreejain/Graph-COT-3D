# Verification Report

Generated: 2026-06-29T14:26:20.952096+00:00

## Summary

- Python files copied: 162
- Total tracked copies: 194
- Broken imports (syntax): 0
- Third-party imports (require pip): 4

## Broken imports

- None detected

## Repository structure (2026-06-29)

All Python packages live under `code/`. Scripts are grouped under `scripts/setup/`, `scripts/eval/`, `scripts/pipeline/`, `scripts/paper/`.

Entry points import `bootstrap.py` to configure `sys.path`.

## Third-party dependencies (install via requirements.txt)

- `docx` (via `python-docx` — paper table export)
- `mpl_toolkits` (matplotlib)
- `psutil` (GPU memory reporting)

## Release-only import fixes (algorithms unchanged)

- `main.py` — compatibility shim re-exporting `run_pipeline.py` (for `clevr.image_runner`)
- `utils/mask_metrics.py` — local `mask_compactness()` (replaces `clevr.extra_node_analysis` import in `background_filter.py`)

## Broken imports

- attributes.yaml: dinov2_path: models/checkpoints/dinov2
- attributes.yaml: shape_checkpoint: checkpoints/shape_classifier_best.pth
- clevr.yaml: color_checkpoint: "checkpoints/color_classifier_best.pth"
- clevr.yaml: material_checkpoint: "checkpoints/material_classifier_best.pth"
- clevr_spatialocc_10k.yaml: color_checkpoint: "checkpoints/color_classifier_best.pth"
- clevr_spatialocc_10k.yaml: material_checkpoint: "checkpoints/material_classifier_best.pth"
- models.yaml: checkpoints_dir: "checkpoints"
- models.yaml: checkpoint: "checkpoints/sam2/sam2.1_hiera_small.pt"
- models.yaml: path: "models/checkpoints/dinov2"
- models.yaml: local_cache: "checkpoints/vggt"
- models.yaml: local_path: "checkpoints/qwen/Qwen2.5-VL-3B"
- phase2_5.yaml: local_path: "checkpoints/qwen/Qwen2.5-VL-3B"
- phase2_5.yaml: load_model: true  # loads from checkpoints/qwen/Qwen2.5-VL-3B when --use_qwen

## Missing checkpoints (expected — download separately)

- SAM2, DINOv2, VGGT, shape head, Qwen weights are not bundled

## Path resolution

- All configs use paths relative to repository root
- Entry scripts set `sys.path` to project root

## Simulated fresh install notes

- Run `conda env create -f environment.yml` on target machine
- Run `python scripts/validate_checkpoints.py` after downloading weights
- Run `python -m pytest tests/ -q` for unit tests

## Original repository

- Source (read-only): `D:\raksa\ECCV\FINAL_FULL_PIPELINE`
- No files in the source repository were modified by this build.
