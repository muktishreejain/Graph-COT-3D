# Reproducing the paper

This page maps every table and figure of the paper to the configuration and command that produce
it, and records what was re-checked for this release (2026-11-29, code on branch `release/public`).
Commands assume the installation in [installation.md](installation.md), the data in
[dataset_preparation.md](dataset_preparation.md), and the repository root as the working directory.

## Status at a glance

| Paper item | Paper value | Re-checked on this release | Result |
|---|---|---|---|
| Table 1: benchmark composition | 1,000 images, 19,974 QA | benchmark regenerated from the CLEVR scene files | **identical**: 10,000 + 9,974 questions; same question, answer and program for every item |
| Table 2: MuseP attributes | 91.60 / 91.12 overall | recomputed from the stored final runs | **identical** (all eight values) |
| Table 3: 3DPSG graph quality | recall 98.19 / 98.32, … | recomputed from the stored final runs | **identical** (all eight values) |
| Table 4: end-to-end QA | 89.34 / 89.89 | programs re-executed on the stored predicted graphs; perception re-run on 2 images | **identical**: 19,974 / 19,974 predictions; the 2-image perception re-run matched all 40 predictions |
| Table 5: component ablation | 80.83 → 88.99 → 89.01 → 89.01 | replay re-run from stored pre-filter snapshots | **identical** (all rows; 9,980 / 9,980 predictions per row) |
| Fig. 4: graph sparsification | e.g. 55.94 / 56.74 at 75% | ablation re-run on the stored final graphs | **identical** (all ten bars) |
| Parser-only accuracy (Sec. 3.3) | 35.4 / 35.5 | parser replay on the stored final graphs | **identical**: 35.37 / 35.46 |
| Shape head crop accuracy | 97.02 (not in the paper) | paper checkpoint re-evaluated on the 97,358 CLEVR-val crops | **identical**: 97.02%, same per-class precision and recall |
| Fig. 2: GED / fidelity examples | qualitative | not re-run | — |
| Fig. 3: VLM comparison | qualitative | produced outside this repository | not reproducible here |
| Table 6: comparison with MDETR / IPRM / LR-Capsule | values from the original papers | not run (the paper reports published numbers) | — |

**What "identical" means here.**

- *Stored runs* are the evaluation outputs that produced the paper:
  - CLEVR: `outputs/clevr_spatialocc_10k/node_harm_fix_n500`
  - CLEVR-CoGenT: `outputs/cogent_spatialocc_10k/full`
- The checks re-ran everything *after* perception with the release code: program execution,
  grading, metric computation, ablation replays and sparsification. The scene graphs they started
  from were the ones the perception stage saved.
- A **full re-run of perception** (SAM 2.1 → VGGT → scene graph) on all 1,000 images was **not**
  repeated for this release. On 2 benchmark images, a fresh run with this release gave the same 40
  predictions as the stored CLEVR run. Expect about 24 s per image on an RTX 4060 Ti without Qwen,
  or roughly 3.5 hours per split. GPU kernels are not guaranteed to be bit-exact across hardware
  and driver versions.

The stored runs are not part of this repository; each one is several GB. Contact the authors if
you need them.

## Seeds and determinism

- **Benchmark generation:** fully deterministic. It takes the first 500 images by index and uses
  `seed: 42` in `configs/clevr_spatialocc_10k.yaml`.
- **Scene-graph construction, program execution, counterfactual validation, Graph-CoT:**
  deterministic, with no sampling. Rebuilding 15 stored scene graphs from their saved stage-03/04
  outputs gave byte-identical JSON.
- **Perception:** frozen models in inference mode. SAM 2.1 automatic mask generation and VGGT run
  on the GPU, where small numerical differences can occur across hardware.
- **Shape-head training:** `--seed 42` (`torch.manual_seed`, `np.random.seed`). Data loading uses
  `num_workers=0` by default.
- **Qwen2.5-VL:** off for all benchmark runs (`--no_qwen`). It only rephrases explanations.

## 1. Build the benchmark (Table 1)

```bash
python tools/benchmark/generate_spatial_questions.py --config configs/clevr_spatialocc_10k.yaml \
    --dataset clevr  --split val  --benchmark spatialocc_10k \
    --output outputs/clevr_spatialocc_10k/spatialquestions.json
python tools/benchmark/generate_spatial_questions.py --config configs/clevr_spatialocc_10k.yaml \
    --dataset cogent --split valB --benchmark spatialocc_10k \
    --output outputs/cogent_spatialocc_10k/spatialquestions.json
```

Expected: 10,000 and 9,974 questions. Each file has a top-level `"questions"` list.

## 2. End-to-end evaluation (Tables 2, 3, 4)

These are the exact settings of the paper runs, as recorded in their `run_manifest.json`:

```bash
# CLEVR split (paper run tag: node_harm_fix_n500)
python tools/eval/evaluate_clevr_questions.py --dataset clevr --split val \
    --config configs/clevr_spatialocc_10k.yaml \
    --questions outputs/clevr_spatialocc_10k/spatialquestions.json \
    --max_images 500 --force --no_qwen --run_tag node_harm_fix_n500

# CLEVR-CoGenT split (paper run tag: full)
python tools/eval/evaluate_clevr_questions.py --dataset cogent --split valB \
    --config configs/clevr_spatialocc_10k.yaml \
    --questions outputs/cogent_spatialocc_10k/spatialquestions.json \
    --no_qwen --run_tag full
```

Outputs go to `outputs/{clevr,cogent}_spatialocc_10k/<run_tag>/`.

| Paper value | File | Field |
|---|---|---|
| Overall QA accuracy | `final_result.json` | `overall_accuracy_all` |
| Spatial / occlusion / counterfactual accuracy | `final_result.json` | `spatial_accuracy`, `occlusion_accuracy`, `counterfactual_accuracy` |
| Perception gap | `spatial_ceiling.json` | `perception_gap` (with `gt_graph_accuracy` = 1.0) |
| Object recall, precision, unmatched nodes | `node_recall_report.json` | `aggregate.object_recall`, `object_precision`, `duplicate_rate` |
| Missing nodes | — | 1 − recall |
| Attribute accuracy (overall / shape / colour / size) | `attribute_eval.json` | `attribute_accuracy`, `shape_accuracy`, `color_accuracy`, `size_accuracy` |

Expected values (paper; this release on the stored graphs):

| Metric (%) | CLEVR | CLEVR-CoGenT |
|---|---|---|
| Overall QA | 89.34 | 89.89 |
| Spatial / Occlusion / Counterfactual | 86.08 / 94.43 / 89.85 | 86.31 / 95.09 / 91.05 |
| Perception gap | 10.66 | 10.11 |
| Object recall / precision | 98.19 / 97.30 | 98.32 / 97.27 |
| Missing / unmatched nodes | 1.81 / 2.09 | 1.68 / 2.09 |
| Attributes: overall / shape / colour / size | 91.60 / 97.38 / 99.41 / 78.01 | 91.12 / 97.71 / 98.93 / 76.73 |

**Re-scoring a finished run.** This step skips perception and recomputes every number above from
the saved scene graphs:

```bash
python tools/eval/rescore_eval_run.py --dataset clevr --split val \
    --eval_dir outputs/clevr_spatialocc_10k/node_harm_fix_n500 \
    --questions outputs/clevr_spatialocc_10k/spatialquestions.json
```

On the stored CoGenT run this printed `"predictions_identical_to_stored": 9974`,
`"overall_accuracy": 0.8989`, and every Table 2–4 value listed above.

## 3. Parser-only accuracy (Sec. 3.3)

```bash
python tools/eval/replay_parser_eval.py \
    --eval_dir  outputs/clevr_spatialocc_10k/node_harm_fix_n500 \
    --questions outputs/clevr_spatialocc_10k/spatialquestions.json \
    --out_dir   outputs/parser_replay/clevr
```

The CoGenT command is the same with the `cogent_spatialocc_10k/full` paths. The values are written
to `summary.json`:

| Field | CLEVR | CLEVR-CoGenT |
|---|---|---|
| `overall.parser_accuracy` (paper: 35.4 / 35.5) | 0.3537 | 0.3546 |
| `overall.gold_accuracy` | 0.8934 | 0.8989 |
| `overall.gold_accuracy_strict` (strict list matching) | 0.8752 | 0.8786 |
| `majority_baseline.overall` | 0.4654 | 0.5032 |

## 4. Component ablation (Table 5)

```bash
python tools/ablation/run_mask_ablation_eval.py \
    --eval-dir outputs/clevr_spatialocc_10k/full \
    --config configs/clevr_spatialocc_10k.yaml \
    --output-base outputs/paper/ablation
```

The replay starts from the **pre-filter snapshots** (`04_object_registry/pre_filter_bootstrap.json`)
saved by the evaluation run `outputs/clevr_spatialocc_10k/full`. It re-applies the background
filter, the phantom filter and graph-aware de-duplication cumulatively, rebuilds the scene graphs,
and re-grades the questions. As the paper states, Table 5 is a replay on an earlier pipeline
version: 499 images and 9,980 questions, without node-identity harmonisation. The command for that
earlier run is the CLEVR command in §2 with `--run_tag full` and without `--max_images` or
`--force`.

Each configuration has its own output folder, and `ablation_summary.json` summarises them all:

| Row | Folder | Obj. recall | Spatial QA | Counterfactual | Overall QA |
|---|---|---|---|---|---|
| Raw SAM2 | `raw_sam2/` | 98.52 | 73.05 | 80.11 | 80.83 |
| + Background filtering | `plus_background_filter/` | 91.78 | 85.31 | 89.63 | 88.99 |
| + Phantom filtering | `plus_phantom_filter/` | 91.07 | 85.73 | 89.48 | 89.01 |
| + Graph-aware de-duplication | `plus_deduplication/` | 91.07 | 85.73 | 89.48 | 89.01 |

Re-running the replay with this release on the stored snapshots reproduced every row exactly.
Snapshots from a *fresh* run of the current pipeline have not been compared with the stored ones.

## 5. Graph sparsification (Fig. 4)

```bash
python tools/ablation/run_graph_fidelity_ablation.py --dataset clevr --split val \
    --eval-dir outputs/clevr_spatialocc_10k/node_harm_fix_n500 \
    --questions-path outputs/clevr_spatialocc_10k/spatialquestions.json \
    --output-base outputs/paper/sparsification_clevr
python tools/ablation/run_graph_fidelity_ablation.py --dataset cogent --split valB \
    --eval-dir outputs/cogent_spatialocc_10k/full \
    --questions-path outputs/cogent_spatialocc_10k/spatialquestions.json \
    --output-base outputs/paper/sparsification_cogent
python tools/paper/plot_graph_sparsification.py \
    --clevr  outputs/paper/sparsification_clevr/graph_fidelity_ablation.json \
    --cogent outputs/paper/sparsification_cogent/graph_fidelity_ablation.json \
    --out    outputs/paper/fig4_graph_sparsification.pdf
```

Nodes are removed deterministically, together with their incident edges, at 75 / 50 / 25 / 10%
retention, and the programs are re-executed on the remaining graph.

| Retention | 100 | 75 | 50 | 25 | 10 |
|---|---|---|---|---|---|
| CLEVR QA (%) | 89.34 | 55.94 | 22.61 | 6.69 | 2.25 |
| CLEVR-CoGenT QA (%) | 89.89 | 56.74 | 23.82 | 6.84 | 2.02 |

These are exactly the bar values in the published figure, and this release reproduces them. The
full-graph rows also give the edge recall (95.05 / 95.12) and edge precision (98.88 / 98.89).

The camera-ready figure was drawn with a script that is not in this repository.
`plot_graph_sparsification.py` re-draws the same data, so the styling may differ; see
`docs/assets/fig4_graph_sparsification_replot.png`.

## 6. Scene-graph quality and qualitative examples (Fig. 2, `results/`)

```bash
python tools/eval/evaluate_scene_graph_quality.py --root outputs/clevr_spatialocc_10k/node_harm_fix_n500
python tools/paper/generate_qualitative_examples.py --root outputs/clevr_spatialocc_10k/node_harm_fix_n500 \
    --n 25 --output-dir results/qualitative_examples
```

The tables in `results/` were produced with these tools during development. They were not
regenerated for this release, and the evaluation run they came from is not recorded in the files.
Fig. 2 shows two individual images from this analysis.

## 7. Shape head

```bash
python tools/train/create_clevr_shape_dataset.py
python tools/train/train_shape_classifier.py --epochs 20 --batch_size 64 --lr 1e-4 --seed 42
python tools/train/evaluate_shape_classifier.py --checkpoint checkpoints/shape_classifier_best.pth
```

Re-evaluating the paper checkpoint with this release gave 97.02% accuracy on the 97,358 CLEVR-val
crops, the same as its stored report (per-class F1: cube 0.969, sphere 0.976, cylinder 0.966).
Re-training was not repeated for this release. See
[training.md](training.md) for the model-selection caveat.

## 8. Items that cannot be reproduced from this repository

- **Fig. 3 (comparison with GPT-4o, Llama 4 Maverick, Phi-4-Multimodal).** The baseline answers were
  obtained outside this code base. `tools/eval/run_gpt4o_mini_evaluation.py` (GPT-4o-mini, which
  needs an OpenAI API key) is a related helper, not the source of the figure.
- **Table 6.** The MDETR, IPRM and LR-Capsule accuracies are quoted from their papers (CLEVR-CoGenT
  Val-B). They were not re-run and are not directly comparable.
