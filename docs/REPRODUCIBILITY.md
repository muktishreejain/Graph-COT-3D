# Reproducibility

## Paper evaluation pipeline

### CLEVR validation (spatial benchmark)

```powershell
python scripts/eval/generate_spatial_questions.py --dataset clevr --split val
python evaluate_clevr_questions.py --dataset clevr --split val --config configs/clevr_spatialocc_10k.yaml
python scripts/eval/score_spatial_ceiling.py --eval_dir outputs/clevr_spatialocc_10k/full
```

### CLEVR-CoGenT

```powershell
python evaluate_clevr_questions.py --dataset cogent --split valB --config configs/clevr_spatialocc_10k.yaml
```

### Graph-CoT explainability (no LLM, fast)

```powershell
python scripts/eval/evaluate_graph_cot.py --dataset both --workers 8 --cache
```

### Qwen verification (optional, slow)

```powershell
python scripts/eval/verify_graph_cot_qwen.py --dataset both --cache --per_category 200
```

### Paper tables

```powershell
python scripts/paper/generate_paper_tables.py
```

## Seeds and determinism

Pipeline seed is set in `configs/default.yaml`. Perception uses fixed model weights;
symbolic reasoning is deterministic given the same scene graph.

## What is NOT modified at inference

- Ground-truth scene JSON is never fed to the perception pipeline
- Qwen never changes symbolic answers (verification only)
