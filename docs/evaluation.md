# Evaluation

All evaluations read the CLEVR-SpatialOcc-10K question files produced in
[dataset_preparation.md](dataset_preparation.md). Commands are run from the repository root.

## 1. End-to-end QA on CLEVR-SpatialOcc-10K

```bash
python tools/eval/evaluate_clevr_questions.py --dataset clevr --config configs/clevr_spatialocc_10k.yaml \
    --questions outputs/clevr_spatialocc_10k/spatialquestions.json \
    --output_dir outputs/clevr_spatialocc_10k/full

python tools/eval/evaluate_clevr_questions.py --dataset cogent --config configs/clevr_spatialocc_10k.yaml \
    --questions outputs/cogent_spatialocc_10k/spatialquestions.json \
    --output_dir outputs/cogent_spatialocc_10k/full
```

For each image, the script runs the full perception and scene-graph pipeline once and then
executes all of that image's questions. Runs resume by default: images that already have
outputs are skipped. The main options are:

| Flag | Effect |
|---|---|
| `--max_images N` | only the first N benchmark images (quick checks) |
| `--force` | recompute images that already have outputs |
| `--no_qwen` / `--use_qwen` | turn the Qwen explanation layer off or on (the benchmark config has it off) |
| `--probabilistic` | uses the optional softmax relation distribution and the probabilistic executor; not used for the paper |
| `--minimal_artifacts` | keep only the scene graph and predictions for each image |

**Protocol (as in the paper).**

- **Programs.** Each question's functional program, as provided by the benchmark, is executed on
  the **predicted** scene graph. This is the oracle-program setting.
- **Answers.** The prediction is compared with the answer obtained by executing the same program on
  the ground-truth scene graph, after normalisation (`benchmark/answer_matcher.py`). Integer and
  yes/no answers must match exactly. Answers that are object lists use lenient matching, as in the
  paper.
- **Categories.** Spatial accuracy pools single-hop and multi-hop questions, occlusion accuracy
  pools presence and count questions, and counterfactual accuracy covers the
  counterfactual-visibility questions.
- **Perception gap.** Executing the programs on the ground-truth graphs gives 100% accuracy, so the
  perception gap is 100 − the accuracy on the predicted graphs.

**Outputs** (in `--output_dir`):

| File | Contents |
|---|---|
| `clevr_results.json` | one record per question: `qid`, `category`, `question`, `ground_truth`, `prediction`, `correct`, `compiled_program`, … |
| `final_result.json` | `overall_accuracy_all`, `spatial_accuracy`, `occlusion_accuracy`, `counterfactual_accuracy`, `accuracy_by_type`, counts |
| `node_recall_report.json` | `aggregate.object_recall`, `object_precision`, `over_detection_rate`, `under_detection_rate`, `duplicate_rate`, … and per-image values |
| `attribute_eval.json` | `shape_accuracy`, `color_accuracy`, `size_accuracy`, `attribute_accuracy` on matched object pairs |
| `spatial_ceiling.json` | `gt_graph_accuracy`, `predicted_graph_accuracy`, `perception_gap`, `edge_construction_gap` |
| `final_report.md`, `run_manifest.json` | readable summary; the flags, paths and config that were used |
| `image_XXXXXX/` | the per-image pipeline outputs and scene graph |

**Smoke test.** On this release, the CLEVR command with `--max_images 2` ran end to end on an
RTX 4060 Ti. On those two images it gave the same 40 predictions as the paper's final CLEVR run.

## 2. Scene-graph metrics (MuseP and 3DPSG tables)

`tools/eval/evaluate_clevr_questions.py` computes these metrics automatically. They can also be recomputed for
an existing output directory:

```bash
python -m graphspar3d.benchmark.node_recall --dataset clevr --split val \
    --config configs/clevr_spatialocc_10k.yaml --eval_dir outputs/clevr_spatialocc_10k/full
python tools/eval/check_attribute_accuracy.py --dataset clevr --split val \
    --config configs/clevr_spatialocc_10k.yaml --eval_dir outputs/clevr_spatialocc_10k/full
```

**Matching.** Predicted nodes are matched one-to-one to ground-truth objects by greedy
nearest-centre matching within **28 px** (`benchmark/node_recall.py`). Attribute accuracy is
measured on the matched pairs.

| Paper metric | Definition |
|---|---|
| Object recall | `aggregate.object_recall`: matched / ground-truth objects, pooled over images |
| Object precision | `aggregate.object_precision`: matched / predicted nodes, pooled over images |
| Missing nodes | Σ false negatives / Σ ground-truth objects (= 1 − recall) |
| Unmatched nodes | `aggregate.duplicate_rate`: the per-image share of predicted nodes without a ground-truth match, averaged over images. Because it is averaged per image, it is not 1 − precision |

## 3. Graph edit distance and fidelity (Fig. 2)

```bash
python tools/eval/evaluate_scene_graph_quality.py --root outputs/clevr_spatialocc_10k/full
```

This script compares the predicted and ground-truth scene graphs that a QA run saved. It reports:

- graph edit distance (GED);
- fidelity: the fraction of an image's questions answered correctly by executing the trace on the
  predicted graph;
- a consistency score, symbolic executability, and structural statistics.

It writes CSV/LaTeX tables, figures and JSON metrics under `results/`. The tables committed in
`results/` were produced this way.

## 4. Graph-CoT explainability

```bash
python tools/eval/evaluate_graph_cot.py --dataset both --config configs/clevr_spatialocc_10k.yaml
python tools/eval/verify_graph_cot_qwen.py --help        # optional Qwen verification layer
```

Graph-CoT is generated deterministically from the execution trace. The evaluation checks that every
Graph-CoT step corresponds to an executed program step.

## 5. Parser-only evaluation

The paper reports the rule-based natural-language parser separately: 35.4% on CLEVR and 35.5% on
CLEVR-CoGenT, using the same predicted scene graphs. Reproduce it with `tools/eval/replay_parser_eval.py`; see
[reproduction.md](reproduction.md#3-parser-only-accuracy-sec-33).

## 6. Baseline comparisons

The paper's comparison with MDETR, IPRM and LR-Capsule uses the accuracies **reported in those
papers** on the full CLEVR-CoGenT Val-B set. None of these baselines was re-run, and the paper
states that the numbers are not directly comparable. The qualitative VLM comparison (Fig. 3) was
produced outside this repository, apart from the GPT-4o-mini helper in
`tools/eval/run_gpt4o_mini_evaluation.py`.
