# Troubleshooting

## CUDA out of memory

- Use `--device cpu` for debugging (slow)
- Run with `--skip_phases_06_09` to skip Qwen
- Reduce batch size in configs if applicable

## Missing checkpoint

```powershell
python scripts/setup/validate_checkpoints.py
```

See [CHECKPOINTS.md](CHECKPOINTS.md).

## SAM2 build fails on Windows

Use the pip package: `pip install sam-2`. Native CUDA extension is optional.

## Qwen very slow (~100s/question)

Use structural Graph-CoT eval instead:

```powershell
python scripts/eval/evaluate_graph_cot.py --dataset clevr --cache
```

Or sample: `python scripts/eval/verify_graph_cot_qwen.py --per_category 50 --limit 10`

## Import errors after clone

Ensure project root is on `PYTHONPATH` (entry scripts add it automatically).
Run commands from the repository root.
