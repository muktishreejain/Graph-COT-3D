# Testing

```bash
python -m pytest tests -q -rs      # -rs lists the reason for every skipped test
```

Results for this release (2026-11-29, Python 3.10.20, PyTorch 2.5.1+cu121, Windows 11):

| Environment | Passed | Skipped | Failed |
|---|---|---|---|
| Full setup (CLEVR data, checkpoints, saved pipeline runs) | 166 | 2 | 0 |
| Clean checkout: no data, no weights, no `outputs/` (what CI sees) | 131 | 37 | 0 |

The 2 tests that skip even in the full setup are structure-only parser cases with no ground-truth
answer. The extra skips in the clean checkout need CLEVR (`data/`) or a saved pipeline run
(`outputs/run_*`, `outputs/clevr_test`).

GitHub Actions ([`.github/workflows/tests.yml`](../.github/workflows/tests.yml)) runs the
clean-checkout configuration on CPU. The workflow has not been run on GitHub yet, because the
repository has not been published.

## What is covered

| Component | Test files | No data needed |
|---|---|---|
| Package layout, `PROJECT_ROOT` / `GRAPHSPAR3D_ROOT`, every module imports, config precedence | `test_package_and_config.py` | yes |
| Command-line entry points start (`--help`) | `test_cli_help.py` | yes |
| MuseP: SAM mask splitting, background/phantom filters, de-duplication, geometry shape fusion, under-detection recovery | `test_mask_split.py`, `test_background_filter.py`, `test_graph_aware_dedup.py`, `test_geometry_shape.py`, `test_under_detection_recovery.py`, `test_object_labeling.py` | yes |
| MuseP shape head: output size, checkpoint save/load | `test_shape_head.py` | yes |
| 3DPSG: Q5–Q95 lifting, geometry reliability, existence and edge confidence, dense sign-based edges, antisymmetry, nearest-behind occlusion, relation-probability softmax, kNN `near` pruning | `test_psg3d_graph.py`, `test_scene_graph_relations.py`, `test_scene_graph_knn.py` | yes |
| SymGrap: benchmark and official CLEVR programs, reasoning trace, query parser, compiler | `test_symgrap_programs.py`, `test_query_parser.py`, `test_clevr_compiler.py`, `test_reasoning.py`, `test_compositional_reasoning.py`, `test_qa_filters.py` | partly |
| Dual explainability: node removal, causal indicator C(x), validator report, Graph-CoT ↔ trace | `test_explain.py`, `test_milestones_m2_m5.py` | yes |
| Metrics: answer matching (lenient lists, synonyms), 28-px one-to-one node matching | `test_metrics.py` | yes |
| Benchmark: budget, determinism, every GT answer equals program execution on the GT graph | `test_benchmark_generation.py` | needs CLEVR scenes |
| Regression on official CLEVR questions | `test_clevr_regression.py` | needs CLEVR + `outputs/clevr_test` |

Data-free tests use the synthetic four-object scene in `tests/synthetic_scene.py`.

## Checked outside pytest

These checks need the GPU, the checkpoints or the stored paper runs, so they are not part of the
unit tests. [reproduction.md](reproduction.md) gives the details.

- **End-to-end GPU run:** `examples/inference_example.py` (about 24 s per image), and a 2-image run
  of `evaluate_clevr_questions.py` that matched the paper run on all 40 predictions.
- **Re-scoring the paper runs** (`tools/eval/rescore_eval_run.py`): 19,974 / 19,974 identical
  predictions.
- **Ablation and sparsification replays, parser replay, shape-head re-evaluation:** all identical to
  the paper.

## Not tested

- **Shape-head training:** the training loop (`tools/train/train_shape_classifier.py`) was not
  re-run. Only the checkpoint format and the evaluation were checked.
- **Full perception re-run:** not repeated on all 1,000 benchmark images.
- **Linux and macOS:** only Windows 11 was used. The CI workflow targets Ubuntu but has not run yet.
- **Qwen2.5-VL explanation layer** (`--use_qwen`): not exercised in this release check.
