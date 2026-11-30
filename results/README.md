# results/

These are the scene-graph quality outputs of `tools/eval/evaluate_scene_graph_quality.py`, which
compares predicted and ground-truth CLEVR scene graphs:

| Folder | Contents |
|---|---|
| `metrics/` | summary JSON (GED, consistency, executability) and an auto-drafted LaTeX results paragraph |
| `tables/` | per-image and summary tables (CSV + LaTeX): GED, fidelity, consistency, executability reasons, graph statistics, the best and worst GED images |
| `figures/` | GED histogram, consistency scores, executability breakdown, graph statistics |
| `qualitative_examples/` | qualitative panel and index of sampled scene graphs |

Regenerate these files with the commands in [docs/evaluation.md](../docs/evaluation.md#3-graph-edit-distance-and-fidelity-fig-2).
Large per-image graph renderings are git-ignored.
