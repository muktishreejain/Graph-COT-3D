# tools/

These are the command-line entry points. Run them from the repository root, and use `--help` on
any script for its options.

| Folder | Scripts |
|---|---|
| `run_pipeline.py` | runs one image through the pipeline: masks → scene graph → answer + explanations |
| `setup/` | `validate_checkpoints.py`, `verify_clevr_data.py`, `setup_dinov2_checkpoint.py`, and the Windows helper scripts `install_windows.ps1` / `clone_external.ps1` |
| `benchmark/` | `generate_spatial_questions.py` (builds CLEVR-SpatialOcc-10K); `verify_convention.py`, `verify_occlusion_sign.py`, `verify_no_duplicate_images.py` (benchmark sanity checks) |
| `train/` | `create_clevr_shape_dataset.py`, `train_shape_classifier.py`, `evaluate_shape_classifier.py`, `test_shape_classifier.py`, and the threshold calibration scripts |
| `eval/` | `evaluate_clevr_questions.py` (main benchmark evaluation), `evaluate_scene_graph_quality.py` (GED / fidelity), `check_attribute_accuracy.py`, `evaluate_graph_cot.py`, `verify_graph_cot_qwen.py`, `run_calibration.py`, `run_gpt4o_mini_evaluation.py`, and other evaluation helpers |
| `ablation/` | `run_mask_ablation_eval.py` (component ablation), plus the replay and re-grading tools for the perception filters |
| `paper/` | `generate_paper_tables.py` and the figure and plot scripts |
| `run/` | batch runners and tools that refresh individual stages of an existing run |

See [docs/reproduction.md](../docs/reproduction.md) for the mapping from paper tables to commands.
