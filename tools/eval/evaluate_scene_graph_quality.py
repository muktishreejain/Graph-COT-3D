#!/usr/bin/env python
"""Command-line entry point for the GraphSpaR-3D scene graph quality evaluation.

Computes Graph Edit Distance, a novel Scene Graph Consistency Score, symbolic
executability/fidelity, and structural graph statistics for already-generated
predicted scene graphs against ground-truth CLEVR scene graphs. Writes
publication-ready figures (300 dpi), CSV/LaTeX tables, raw metrics JSON, and
an auto-drafted conference-style results subsection under results/.

No model is trained or run -- this script only reads existing scene graph
JSON files from disk.

Examples
--------
Evaluate a full pipeline run laid out as outputs/<run>/<split>/image_XXXXXX/
{scene_graph.json, gt_scene_graph.json, predictions.json}:

    python tools/eval/evaluate_scene_graph_quality.py --root outputs/clevr_spatialocc_10k/full

Evaluate predicted/ground-truth graphs stored in two flat directories,
matched by filename stem:

    python tools/eval/evaluate_scene_graph_quality.py --pred-dir preds/ --gt-dir gt/

Speed up GED on a large dataset with a subsample and parallel workers:

    python tools/eval/evaluate_scene_graph_quality.py --root outputs/milestones_full_eval/n500 \\
        --sample 200 --workers 8 --ged-timeout 5
"""

from graphspar3d.sg_quality_eval.pipeline import main

if __name__ == "__main__":
    main()
