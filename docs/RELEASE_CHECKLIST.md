# Release Checklist

- [ ] `conda env create -f environment.yml` succeeds
- [ ] `scripts/setup/clone_external.ps1` completes
- [ ] All checkpoints pass `scripts/setup/validate_checkpoints.py`
- [ ] `python run_pipeline.py --image samples/CLEVR_val_000000.png` runs
- [ ] CLEVR data placed under `data/CLEVR_v1.0/`
- [ ] `evaluate_clevr_questions.py --limit_images 1` completes
- [ ] Graph-CoT eval: `scripts/eval/evaluate_graph_cot.py --limit 100`
- [ ] README citation updated before publication
- [ ] LICENSE author line updated
- [ ] No secrets or local paths committed
