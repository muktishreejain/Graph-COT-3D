# FinalFullCode

**Neuro-symbolic spatial reasoning on CLEVR with Graph Chain-of-Thought (Graph-CoT)**

Official code release for our ACCV paper. This repository turns a single image into a
3D scene graph, answers spatial/occlusion questions with a **symbolic executor**, and
produces **Graph-CoT** traces that explain each reasoning step. Optional Qwen2.5-VL
verification reads those traces but **never changes the symbolic answer**.

---

## Table of contents

- [What this repo does](#what-this-repo-does)
- [Repository layout](#repository-layout)
- [Pipeline architecture](#pipeline-architecture)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Running evaluation](#running-evaluation)
- [Reproducing paper results](#reproducing-paper-results)
- [Documentation](#documentation)
- [Citation](#citation)
- [License](#license)

---

## What this repo does

| Step | Component | Output |
|------|-----------|--------|
| 1 | SAM 2.1 automatic masks | Object segments |
| 2 | DINOv2 classifiers | Shape, color, material |
| 3 | VGGT geometry | Depth / 3D points |
| 4 | Mask lifting | Per-object 3D registry |
| 5 | Scene graph builder | Nodes + spatial/occlusion edges |
| 6 | Symbolic executor | **Answer** (deterministic) |
| 7 | Graph-CoT | Step-by-step reasoning trace |
| 8 | Qwen2.5-VL *(optional)* | Explanation verification only |

**Design principle:** Perception builds the graph; reasoning answers questions; the LLM
only explains or verifies — it does not grade or override symbolic results.

---

## Repository layout

```
FinalFullCode/
│
├── run_pipeline.py              # Run perception + scene graph on one image
├── evaluate_clevr_questions.py    # Batch CLEVR / CoGenT evaluation
├── bootstrap.py                   # Adds code/ to Python path (auto-imported)
│
├── code/                          # All Python source (see code/README.md)
│   ├── perception/                # Mask refinement & filters
│   ├── models/                    # SAM2, DINOv2, VGGT, classifiers
│   ├── pipeline/                  # Stages 01–05 orchestration
│   ├── graph/                     # Scene graph construction
│   ├── core/                      # Scene graph I/O
│   ├── reasoning/                 # Symbolic executor + Graph-CoT
│   ├── counterfactual/            # Causal visibility (Phase 07)
│   ├── clevr/                     # Evaluation harness & metrics
│   ├── llm/                       # Qwen verification layer
│   ├── xai/                       # Evidence subgraphs
│   ├── uncertainty/               # Confidence calibration
│   ├── visualization/             # Scene graph plots
│   ├── pipeline_io/               # Config & output management
│   ├── utils/                     # Checkpoints, spatial math
│   └── datasets/                  # Training data loaders
│
├── scripts/                       # CLI tools (grouped by purpose)
│   ├── setup/                     # Install, checkpoints, data verify
│   ├── eval/                      # Benchmarks, Graph-CoT, reports
│   ├── pipeline/                  # Full pipeline wrappers
│   └── paper/                     # LaTeX / CSV table generation
│
├── configs/                       # YAML configuration (merged at runtime)
├── docs/                          # Detailed guides
├── tests/                         # Unit & regression tests
├── samples/                       # Example CLEVR image
├── prompts/                       # LLM prompt templates
├── checkpoints/                   # Model weights (download separately)
├── data/                          # CLEVR datasets (download separately)
└── outputs/                       # Run artifacts (git-ignored)
```

Each package under `code/` has its own `README.md` describing its role.

---

## Pipeline architecture

```mermaid
flowchart LR
    IMG[Image] --> S1[SAM2 Masks]
    S1 --> S2[DINOv2 Attributes]
    S2 --> S3[VGGT Geometry]
    S3 --> S4[3D Lifting]
    S4 --> SG[Scene Graph]
    Q[Question] --> RE[Symbolic Executor]
    SG --> RE
    RE --> A[Answer]
    RE --> COT[Graph-CoT Trace]
    COT --> QW[Qwen Verify]
```

**Stage output folders** (under `outputs/run_*/`):

| Folder | Stage |
|--------|-------|
| `01_masks/` | SAM2 segmentations |
| `02_attributes/` | Shape / color / material |
| `03_geometry/` | VGGT depth & points |
| `04_object_registry/` | 3D object registry |
| `05_scene_graph/` | Final scene graph JSON |
| `06_reasoning/` | Parsed query + execution trace |
| `07_counterfactual/` | Causal visibility tests |
| `08_graph_cot/` | Graph-CoT steps |
| `09_qwen/` | Optional LLM verification |

---

## Installation

### 1. Create environment

```powershell
cd FinalFullCode
conda env create -f environment.yml
conda activate finalfullcode
```

Or with pip:

```powershell
conda create -n finalfull python=3.10 -y
conda activate finalfull
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. Clone external model code

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup/clone_external.ps1
```

### 3. Download checkpoints

Follow [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md), then verify:

```powershell
python scripts/setup/setup_dinov2_checkpoint.py
python scripts/setup/validate_checkpoints.py
```

### 4. Download CLEVR data

Follow [docs/DATASET_SETUP.md](docs/DATASET_SETUP.md). Place datasets under `data/`.

---

## Quick start

### One image (perception + scene graph)

```powershell
python run_pipeline.py --image samples/CLEVR_val_000000.png --device cuda --skip_phases_06_09
```

With reasoning and Graph-CoT on a question:

```powershell
python run_pipeline.py --image samples/CLEVR_val_000000.png --device cuda ^
  --question "How many spheres are to the left of the red cube?"
```

### Smoke-test evaluation (5 images)

```powershell
python evaluate_clevr_questions.py --dataset clevr --split val --limit_images 5
```

---

## Running evaluation

### CLEVR validation

```powershell
python evaluate_clevr_questions.py --dataset clevr --split val --config configs/clevr.yaml
```

### CLEVR-CoGenT (valB)

```powershell
python evaluate_clevr_questions.py --dataset cogent --split valB --config configs/clevr.yaml
```

### Spatial + occlusion benchmark (10K questions)

```powershell
python scripts/eval/generate_spatial_questions.py --dataset clevr --split val
python evaluate_clevr_questions.py --dataset clevr --split val --config configs/clevr_spatialocc_10k.yaml
python scripts/eval/score_spatial_ceiling.py --dataset clevr --split val
```

### Graph-CoT explainability (fast, no LLM)

```powershell
python scripts/eval/evaluate_graph_cot.py --dataset both --workers 8 --cache
```

### Qwen verification (optional, slow)

```powershell
python scripts/eval/verify_graph_cot_qwen.py --dataset both --cache --per_category 200
```

---

## Reproducing paper results

Full workflow: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)

```powershell
# End-to-end val pipeline
python scripts/eval/run_clevr_val_full.py --dataset clevr --split val --no_qwen

# Paper tables
python scripts/paper/generate_paper_tables.py
```

**Expected outputs:**

| Run type | Location |
|----------|----------|
| Single image | `outputs/run_*/` |
| CLEVR eval | `outputs/<benchmark>/full/summary.json` |
| Graph-CoT metrics | `outputs/graph_cot/` |
| Paper tables | `outputs/paper/` |

---

## Documentation

| Guide | Contents |
|-------|----------|
| [docs/QUICK_START.md](docs/QUICK_START.md) | Minimal commands |
| [docs/INSTALL.md](docs/INSTALL.md) | Full install steps |
| [docs/DATASET_SETUP.md](docs/DATASET_SETUP.md) | CLEVR & CoGenT paths |
| [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md) | Model weight download |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Paper numbers |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Common issues |
| [code/README.md](code/README.md) | Source code map |
| [scripts/README.md](scripts/README.md) | Script index |

---

## Citation

```bibtex
@inproceedings{placeholder2026accv,
  title   = {Placeholder --- update before publication},
  author  = {Authors},
  booktitle = {ACCV},
  year    = {2026}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).
