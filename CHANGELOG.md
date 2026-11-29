# Changelog

## 1.0.0: public release (unreleased)

This is the code accompanying the GraphSpaR3D paper, restructured for release. Compared with the
code used for the paper's experiments:

### Behaviour

- **Every result in the paper is unchanged.** With this release's code, all values in Tables 1–5,
  Fig. 4 and the parser-only accuracy are reproduced exactly from the stored evaluation runs. See
  [docs/reproduction.md](docs/reproduction.md).
- **Fixed:** official CLEVR programs, which pass their arguments in `value_inputs` (for example
  `filter_color` + `["red"]`), were routed to the CLEVR-SpatialOcc-10K interpreter and failed with
  `Could not parse compound filter`. `symgrap.spatial_program.is_spatial_program` now sends them to
  the generic CLEVR interpreter. Benchmark programs never use `value_inputs`, so their execution is
  unchanged (19,974 / 19,974 identical predictions after the fix).
- **Removed:** the optional, non-default `ordspar` scene-graph backend, an unpublished follow-up that
  is not part of the paper. `Stage05SceneGraph(backend=...)` now accepts only `"heuristic"`. Scene
  graphs from the default path are byte-identical to before.
- **DINOv2:** the checkpoint now resolves to `checkpoints/dinov2_vitb14` (ViT-B/14, as in the
  paper). The old fallback to `checkpoints/dinov2`, which could load a ViT-L copy, is gone. The old
  location `models/checkpoints/dinov2` is still accepted.

### Structure

- Library code moved into the installable package `graphspar3d/`, with sub-packages named after
  the paper's modules: `musep`, `psg3d`, `symgrap`, `explain`, plus `benchmark`, `sg_quality_eval`,
  `pipeline` and others. Paths resolve through `graphspar3d.paths.PROJECT_ROOT`.
- Command-line tools moved to `tools/`; development scripts moved to `experiments/`.
- New tools:
  - `tools/eval/rescore_eval_run.py`
  - `tools/eval/replay_parser_eval.py`
  - `tools/paper/plot_graph_sparsification.py`
  - `tools/setup/clone_external.py`
  - `tools/setup/download_checkpoints.py`
  - `examples/inference_example.py`
- Pinned environment: `requirements.txt` and `environment.yml`, with SAM 2 and VGGT at fixed commits.
- Documentation (`docs/`), citation metadata, tests for every paper module, and CPU CI.

### Tests

- Two stale tests were updated to the current, paper-producing behaviour:
  - `test_scene_graph_knn.py`: directional edges are dense and never pruned.
  - `test_geometry_shape.py`: a low-confidence abstention returns the classifier argmax, flagged as
    unreliable.
- `test_clevr_regression.py` now skips when CLEVR is not available.
