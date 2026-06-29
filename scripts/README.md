# Scripts

| Folder | Purpose |
|--------|---------|
| `setup/` | Environment, checkpoints, external repos, data verification |
| `eval/` | CLEVR evaluation, Graph-CoT metrics, spatial ceiling, reports |
| `pipeline/` | Full pipeline wrappers (perception + phases 06–09) |
| `paper/` | Generate LaTeX/CSV tables for the paper |

## Common commands

```powershell
python scripts/setup/validate_checkpoints.py
python scripts/eval/evaluate_graph_cot.py --dataset clevr --cache
python scripts/paper/generate_paper_tables.py
```
