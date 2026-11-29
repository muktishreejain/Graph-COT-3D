# GraphSpaR3D: Neuro-Symbolic 3D Scene Graph Spatial Reasoning for Explainable Visual Question Answering

**Official implementation.** Publication status: **preprint**. The venue, DOI and paper link will
be added once they are final.

**Raksa Ruba S**<sup>1</sup>, **Mukti Shree Jain**<sup>2</sup>, **Athira Nambiar**<sup>3,\*</sup>

<sup>1</sup> Department of Data Science and Business Systems, <sup>2</sup> Department of Computing Technologies,
<sup>3</sup> Department of Computational Intelligence. School of Computing, Faculty of Engineering and Technology,
SRM Institute of Science and Technology, Kattankulathur 603203, Tamil Nadu, India.
<sup>\*</sup> Corresponding author.

<p align="center">
  <img src="docs/assets/fig1_framework_overview.png" width="95%" alt="GraphSpaR3D framework: MuseP perception, 3DPSG scene-graph construction, SymGrap symbolic reasoning, and the dual explainability layer.">
</p>

---

## Contents

1. [Overview](#overview)
2. [Abstract](#abstract)
3. [Key contributions](#key-contributions)
4. [Method](#method)
5. [Repository structure](#repository-structure)
6. [Installation](#installation)
7. [Dataset and benchmark preparation](#dataset-and-benchmark-preparation)
8. [Training](#training)
9. [Running the pipeline](#running-the-pipeline)
10. [Evaluation](#evaluation)
11. [Results reported in the paper](#results-reported-in-the-paper)
12. [Reproducing the paper](#reproducing-the-paper)
13. [Ablation studies](#ablation-studies)
14. [Checkpoints](#checkpoints)
15. [Qualitative results](#qualitative-results)
16. [Citation](#citation)
17. [License](#license)
18. [Acknowledgements](#acknowledgements)
19. [Contact](#contact)

---

## Overview

GraphSpaR3D answers spatial, occlusion and counterfactual questions about a single RGB image. It
first builds an explicit **3D scene graph**: objects are segmented with SAM 2.1, described with
DINOv2 and HSV features, and lifted into 3D with VGGT. It then **executes a symbolic program** on
this graph. Every answer comes with an ordered execution trace, a counterfactual check of which
graph elements it depends on, and a Graph Chain-of-Thought explanation.

The repository also contains the code that builds **CLEVR-SpatialOcc-10K**. This benchmark has
19,974 question–answer pairs over 1,000 CLEVR and CLEVR-CoGenT validation images.

> **Evaluation protocol.** The reported results execute each question's **benchmark-provided
> functional program** (oracle-program setting, as in IEP and NS-VQA) on the *predicted* scene
> graph. The rule-based natural-language parser is included and is evaluated separately: it reaches
> 35.4% on CLEVR and 35.5% on CLEVR-CoGenT. See [docs/evaluation.md](docs/evaluation.md).

## Abstract

Spatial reasoning and visual question answering from a single three-dimensional (3D) RGB image
require recovering object geometry, modeling spatial relationships and composing multi-step
reasoning over structured scene representations. While recent vision-language models demonstrate
strong visual understanding capabilities, their reasoning typically underperforms in
three-dimensional, occlusion-heavy spatial reasoning scenarios and possess limited explainability,
making the decision process difficult to interpret and verify. To this end, we propose a novel
neuro-symbolic framework, leveraging 3D Scene Graphs towards Spatial Reasoning i.e. GraphSpaR3D,
an explainable 3D visual question answering model developed for occlusion heavy scenes. The
proposed framework utilizes an integration of 3D scene graphs, symbolic operations and dual
explainability and reasoning to generate interpretable, explainable answers with regards to queries
in spatial analysis and occlusion-aware contexts. Experiments are conducted on the CLEVR and
CLEVR-CoGenT splits of the proposed in-house benchmark CLEVR-SpatialOcc-10K. Experimental results
demonstrate that GraphSpaR3D achieves 89.34% and 89.89% accuracy on the CLEVR and CLEVR-CoGenT
splits while providing an interpretable, executable reasoning trace for every answer.

## Key contributions

- **GraphSpaR3D**, a neuro-symbolic framework. It combines perception from foundation models, a
  probabilistic object-centric 3D scene graph, and deterministic graph-grounded reasoning, and it
  adds Graph Chain-of-Thought explanations and counterfactual validation.
- **CLEVR-SpatialOcc-10K**, a benchmark with two parallel test splits taken from the CLEVR and
  CLEVR-CoGenT validation sets. Each split has 500 images, and together they hold 19,974 QA pairs
  covering spatial, occlusion and counterfactual questions.
- **Four modules**: MuseP (multi-stage scene perception), 3DPSG (3D probabilistic scene-graph
  construction), SymGrap (symbolic graph reasoning), and a dual explainability and reasoning layer.

## Method

| Module | What it does | Code |
|---|---|---|
| **MuseP**: multi-stage scene perception | SAM 2.1 (Hiera-S) automatic masks, refined by background filtering, phantom filtering and graph-aware de-duplication. Shape comes from frozen DINOv2 ViT-B/14 features with a linear head and a geometry override. Colour comes from HSV voting. Size comes from VGGT 3D extents. VGGT-1B produces the dense point map. | [`graphspar3d/musep`](graphspar3d/musep) |
| **3DPSG**: 3D probabilistic scene graph | Object lifting with Q5–Q95 depth filtering gives a centroid, an extent and geometry reliability. Nodes carry an existence confidence. Every ordered pair gets dense `left_of/right_of` and `front_of/behind` edges from the signs of the centroid differences. Pairwise `occludes/occluded_by` edges use a nearest-behind rule. An optional softmax relation distribution is available but was not used for the reported results. | [`graphspar3d/psg3d`](graphspar3d/psg3d) |
| **SymGrap**: symbolic graph reasoning | Executes CLEVR functional programs (or programs from the rule-based parser) on the graph and records an ordered execution trace. | [`graphspar3d/symgrap`](graphspar3d/symgrap) |
| **Dual explainability** | Counterfactual validation removes each node or edge used by the trace and re-executes the program; an element counts as causally relevant when the answer changes. A Graph Chain-of-Thought is generated from the trace, and Qwen2.5-VL-3B can optionally rephrase it. Qwen never changes the answer. | [`graphspar3d/explain`](graphspar3d/explain), [`graphspar3d/symgrap/graph_cot.py`](graphspar3d/symgrap/graph_cot.py) |

[docs/methodology.md](docs/methodology.md) gives every equation of the paper with the function that implements it.

## Repository structure

```
GraphSpaR3D/
├── graphspar3d/                 # installable package (pip install -e .)
│   ├── musep/                   #   MuseP: model adapters (SAM 2.1, VGGT, DINOv2) + perception refinement
│   ├── psg3d/                   #   3DPSG: scene-graph builder, relation probabilities, uncertainty, stages 01-05
│   ├── symgrap/                 #   SymGrap: gold-program executor, query parser, reasoning trace, Graph-CoT
│   ├── explain/                 #   counterfactual validation, evidence subgraphs, Qwen2.5-VL explanation layer
│   ├── benchmark/               #   CLEVR-SpatialOcc-10K generation, GT scene graphs, grading, paper metrics
│   │   └── analysis/            #   diagnostic analyses used during development
│   ├── sg_quality_eval/         #   graph edit distance, fidelity, executability, consistency
│   ├── pipeline/                #   end-to-end runner (end_to_end.py) and reasoning phases (phases2_5.py)
│   ├── core/  pipeline_io/  utils/  visualization/
│   └── paths.py                 #   project-root resolution (GRAPHSPAR3D_ROOT)
├── configs/                     # YAML configuration (pipeline thresholds, models, benchmark)
├── tools/                       # command-line entry points
│   ├── run_pipeline.py          #   single image -> scene graph -> answer + explanation
│   ├── setup/  benchmark/  train/  eval/  ablation/  paper/  run/
├── experiments/                 # development scripts kept for transparency (not needed to reproduce)
├── tests/                       # unit and regression tests (pytest)
├── examples/images/             # sample CLEVR renders (CC BY 4.0)
├── docs/                        # installation, data, method, training, evaluation, troubleshooting
├── results/                     # scene-graph quality tables and figures (GED / fidelity)
├── datasets/clevr_shapes/       # shape-head crop statistics (crops are generated, not tracked)
├── checkpoints/                 # model weights (not tracked; see checkpoints/README.md)
└── data/                        # CLEVR / CLEVR-CoGenT (not tracked; see data/README.md)
```

## Installation

The full guide is [docs/installation.md](docs/installation.md). In short (tested with Python 3.10,
PyTorch 2.5.1, CUDA 12.1, an RTX 4060 Ti with 8 GB, on Windows 11):

```bash
conda create -n graphspar3d python=3.10 -y
conda activate graphspar3d
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python tools/setup/clone_external.py --install    # SAM 2 + VGGT at the commits used for the paper
pip install -e .
python tools/setup/download_checkpoints.py        # SAM 2.1, VGGT-1B, DINOv2 ViT-B/14 (pinned revisions)
```

The shape-head checkpoint is described in [checkpoints/README.md](checkpoints/README.md).

## Dataset and benchmark preparation

CLEVR v1.0 and CLEVR-CoGenT v1.0 are not redistributed; download them from the
[official CLEVR page](https://cs.stanford.edu/people/jcjohns/clevr/) into `data/` (see
[docs/dataset_preparation.md](docs/dataset_preparation.md)). CLEVR-SpatialOcc-10K is then
generated deterministically from the official scene annotations:

```bash
python tools/benchmark/generate_spatial_questions.py --config configs/clevr_spatialocc_10k.yaml \
    --dataset clevr  --split val  --benchmark spatialocc_10k \
    --output outputs/clevr_spatialocc_10k/spatialquestions.json
python tools/benchmark/generate_spatial_questions.py --config configs/clevr_spatialocc_10k.yaml \
    --dataset cogent --split valB --benchmark spatialocc_10k \
    --output outputs/cogent_spatialocc_10k/spatialquestions.json
```

The benchmark uses the first 500 validation images of each split (by image index) and 20
questions per image. The budget per image is 5 spatial single-hop, 5 spatial multi-hop,
3 occlusion-presence, 3 occlusion-count and 4 counterfactual questions. Regenerating it produces
**10,000 + 9,974 = 19,974** questions that are identical to the ones used in the paper (checked
by question, answer and program).

## Training

The only trained component is the **linear shape head** on frozen DINOv2 ViT-B/14 features. All
other models are used frozen, and scene-graph construction, reasoning and explanation are
deterministic.

```bash
python tools/train/create_clevr_shape_dataset.py          # CLEVR train/val object crops -> datasets/clevr_shapes/
python tools/train/train_shape_classifier.py --epochs 20 --batch_size 64 --lr 1e-4 --seed 42
python tools/train/evaluate_shape_classifier.py --checkpoint checkpoints/shape_classifier_best.pth
```

See [docs/training.md](docs/training.md), which also covers the threshold calibration scripts.

## Running the pipeline

```bash
python tools/run_pipeline.py --image examples/images/clevr_sample_1.png --device cuda \
    --question "How many objects are to the left of the blue cylinder?"
```

The run is written to `outputs/run_<timestamp>/`. It holds one folder per stage:

| Folder | Contents |
|---|---|
| `01_masks/` | masks |
| `02_attributes/` | object attributes |
| `03_geometry/` | VGGT point map and 3D objects |
| `04_object_registry/` | object registry |
| `05_scene_graph/` | the scene graph (`scene_graph.json`, `.png`) |
| `06_reasoning/` | reasoning trace and evidence subgraph |
| `07_counterfactual/` | counterfactual validation |
| `08_graph_cot/` | Graph Chain-of-Thought |
| `09_qwen/` | Qwen explanation |

Two summary files sit next to them: `run_summary.json` and `pipeline_summary.json`. Pass
`--no_qwen` to skip the language model and `--skip_phases_06_09` to stop at the scene graph.

## Evaluation

```bash
# End-to-end QA on CLEVR-SpatialOcc-10K (perception -> scene graph -> gold-program execution)
python tools/eval/evaluate_clevr_questions.py --dataset clevr  --config configs/clevr_spatialocc_10k.yaml \
    --questions outputs/clevr_spatialocc_10k/spatialquestions.json --output_dir outputs/clevr_spatialocc_10k/full
python tools/eval/evaluate_clevr_questions.py --dataset cogent --config configs/clevr_spatialocc_10k.yaml \
    --questions outputs/cogent_spatialocc_10k/spatialquestions.json --output_dir outputs/cogent_spatialocc_10k/full
```

Each run writes the following files:

| File | Contents |
|---|---|
| `clevr_results.json` | per-question records |
| `final_result.json` | overall and per-category accuracy |
| `node_recall_report.json` | object recall, precision and missing/unmatched nodes |
| `attribute_eval.json` | attribute accuracy |
| `spatial_ceiling.json` | GT-graph vs predicted-graph accuracy |
| `final_report.md` | human-readable summary |

Run the tests with `python -m pytest tests -q` (see [docs/testing.md](docs/testing.md)).
[docs/evaluation.md](docs/evaluation.md) defines every metric and lists the scene-graph quality
(GED / fidelity), Graph-CoT and parser-only evaluations.

## Results reported in the paper

These numbers are copied from the paper. Its evaluation protocol: predicted nodes are
matched one-to-one to ground-truth objects by greedy nearest-centre matching within 28 px, and QA
accuracy compares program execution on the predicted graph with execution on the ground-truth graph.

**MuseP: attribute accuracy (%)**

| Metric | CLEVR | CLEVR-CoGenT |
|---|---|---|
| Overall attribute accuracy | 91.60 | 91.12 |
| Shape | 97.38 | 97.71 |
| Colour | 99.41 | 98.93 |
| Size | 78.01 | 76.73 |

**3DPSG: scene-graph quality (%)**

| Metric | CLEVR | CLEVR-CoGenT |
|---|---|---|
| Object recall | 98.19 | 98.32 |
| Object precision | 97.30 | 97.27 |
| Missing nodes | 1.81 | 1.68 |
| Unmatched nodes | 2.09 | 2.09 |

**End-to-end reasoning on CLEVR-SpatialOcc-10K (%)**

| Metric | CLEVR | CLEVR-CoGenT |
|---|---|---|
| Overall QA accuracy | **89.34** | **89.89** |
| Occlusion reasoning | 94.43 | 95.09 |
| Spatial reasoning | 86.08 | 86.31 |
| Counterfactual reasoning | 89.85 | 91.05 |
| Perception gap (100 − accuracy) | 10.66 | 10.11 |

**Reproduction status.** With this release's code, every value in these tables was recomputed from
the scene graphs saved by the paper's evaluation runs, and all of them match. All 19,974 answers
are identical. Running the perception stage from scratch was checked on two images, which matched;
it was not repeated on all 1,000 images. Details are in [docs/reproduction.md](docs/reproduction.md).

Limitations stated in the paper:

- Results use oracle functional programs on synthetic CLEVR scenes.
- Occlusion ground truth comes from a geometric rule (the same nearest-behind rule the pipeline
  uses), and the occlusion answers are strongly skewed towards a single value.
- Counterfactual validation is demonstrated on individual scenes, not evaluated at benchmark scale.

## Reproducing the paper

[docs/reproduction.md](docs/reproduction.md) maps each table and figure of the paper to the
following:

- its configuration
- the command that produces it
- the output file it reads
- whether it was re-run on this release

## Ablation studies

The paper reports two ablations:

- **Component-wise ablation** (Table 5, CLEVR split, a replay on 499 images / 9,980 questions):
  raw SAM2 → + background filtering → + phantom filtering → + graph-aware de-duplication.
  It is produced by [`tools/ablation/run_mask_ablation_eval.py`](tools/ablation/run_mask_ablation_eval.py).
- **Scene-graph sparsification** (Fig. 4): QA accuracy as nodes and edges are removed. It is
  produced by [`tools/ablation/run_graph_fidelity_ablation.py`](tools/ablation/run_graph_fidelity_ablation.py)
  and plotted with [`tools/paper/plot_graph_sparsification.py`](tools/paper/plot_graph_sparsification.py).

Re-running both ablations with this release on the stored paper runs reproduces every value in Table 5
and Fig. 4 exactly. The commands are in [docs/reproduction.md](docs/reproduction.md).

## Checkpoints

| Component | Source | Location |
|---|---|---|
| SAM 2.1 Hiera-Small | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) (`sam2.1_hiera_small.pt`) | `checkpoints/sam2/` |
| VGGT-1B | [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) | `checkpoints/vggt/` (Hugging Face cache) |
| DINOv2 ViT-B/14 | [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) | `checkpoints/dinov2_vitb14/` |
| Qwen2.5-VL-3B-Instruct (optional) | [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | `checkpoints/qwen/Qwen2.5-VL-3B/` |
| Shape head (ours) | trained with `tools/train/train_shape_classifier.py` | `checkpoints/shape_classifier_best.pth` |

The trained shape-head checkpoint has not been published yet; see [checkpoints/README.md](checkpoints/README.md).

## Qualitative results

<p align="center">
  <img src="docs/assets/fig2_scene_graph_ged_fidelity.png" width="90%" alt="Predicted vs. ground-truth scene graphs with fidelity and graph edit distance.">
</p>
<p align="center"><em>Predicted vs. ground-truth scene graphs, with fidelity, GED, the query, and predicted and ground-truth answers.</em></p>

<p align="center">
  <img src="docs/assets/fig3_qualitative_vlm_comparison.png" width="95%" alt="Qualitative comparison of GraphSpaR3D with vision-language models on CLEVR-SpatialOcc-10K.">
</p>
<p align="center"><em>Qualitative comparison on CLEVR-SpatialOcc-10K. GraphSpaR3D reports an ordered symbolic trace over the 3D scene graph.</em></p>

## Citation

If you use this repository, our proposed architecture, methodology, or experimental findings in
your research, please cite our associated paper:

```bibtex
@misc{graphspar3d2026,
  title  = {{GraphSpaR3D}: Neuro-Symbolic {3D} Scene Graph Spatial Reasoning for Explainable Visual Question Answering},
  author = {{Raksa Ruba S} and Jain, Mukti Shree and Nambiar, Athira},
  year   = {2026},
  note   = {Preprint}
}
```

GitHub also offers this entry through the *Cite this repository* button, which is generated from
[`CITATION.cff`](CITATION.cff).

**Academic credit.** Citation is a scholarly expectation, not a condition of the software license
(see [License](#license)). We ask that you:

- cite the paper whenever you use the GraphSpaR3D method, the CLEVR-SpatialOcc-10K benchmark, or
  results obtained with this code;
- state in your paper or documentation that modifications or extensions build on GraphSpaR3D;
- name this implementation as the source when you report numbers reproduced with it;
- do not present the GraphSpaR3D architecture, methodology or benchmark as your own work.

## License

**The license has not been chosen yet.** It is awaiting a decision by the authors and their
institution. Until a `LICENSE` file is added to this repository, no license is granted: all rights
are reserved by the authors, and the code is shared for reading and academic review.

Third-party components keep their own licenses. These include SAM 2.1, VGGT, DINOv2 and
Qwen2.5-VL, and CLEVR (CC BY 4.0).

## Acknowledgements

This work builds on several open models and datasets:

- [SAM 2](https://github.com/facebookresearch/sam2)
- [VGGT](https://github.com/facebookresearch/vggt)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)
- [CLEVR and CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/) (Johnson et al., CVPR 2017)

We thank their authors for releasing them.

## Contact

For questions about the paper, contact the corresponding author, **Athira Nambiar**
(athiram@srmist.edu.in). For problems with the code, please open an issue (see
[CONTRIBUTING.md](CONTRIBUTING.md)).
