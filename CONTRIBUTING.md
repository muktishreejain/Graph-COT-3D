# Contributing

Thank you for your interest in GraphSpaR3D. This repository is the reference implementation of a
published paper. Our first priority is that it keeps reproducing the reported results, so changes
that would alter those results are handled carefully (see below).

## Reporting issues

Please open a GitHub issue that includes:

1. what you ran (the exact command and any config changes);
2. what you expected and what happened (the error message or traceback, and the relevant part of
   `final_report.md` or the log);
3. your environment: OS, GPU, Python, PyTorch/CUDA, and the output of
   `python tools/setup/validate_checkpoints.py`;
4. for benchmark questions, the `qid` and image index.

Do **not** attach CLEVR images in bulk, model weights, or any personal data.

For questions about the paper itself, contact the corresponding author (see the README).

## Pull requests

- Fork the repository and create a branch from `main`.
- Install the development tools with `pip install -e ".[dev]"` and `pre-commit install`.
- Run `python -m pytest tests -q` before you open the pull request, and add tests for new behaviour.
  Tests must not require CLEVR data or model weights. Mark tests that do need them with
  `pytest.skip` when the resource is missing.
- Keep changes focused: one fix or feature per pull request.

**Changes that affect results.** Some changes would make the code stop reproducing the paper:

- perception thresholds in `configs/`;
- scene-graph construction;
- program execution;
- answer matching;
- benchmark generation.

Such changes must stay opt-in, behind a configuration flag whose default reproduces the paper.
Please describe the change's effect on CLEVR-SpatialOcc-10K in the pull request.

## Code style

- Python 3.10 with type hints on public functions, and a docstring on every public module, class
  and function.
- Use `logging` rather than `print` in library code (`graphspar3d/`). Command-line tools in
  `tools/` may print summaries.
- Build every path from `graphspar3d.paths.PROJECT_ROOT` or from command-line arguments. Never
  hard-code absolute paths.
- Run `ruff check .` and keep it clean.

## Code of conduct

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
