# Installation

## Tested environment

The paper's results were produced in the following environment, and the release was checked in
it too:

| Component | Version |
|---|---|
| OS | Windows 11 Pro |
| GPU | NVIDIA GeForce RTX 4060 Ti, 8 GB VRAM (driver 610.88) |
| CPU / RAM | Intel Core i7, 32 GB |
| Python | 3.10 |
| PyTorch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 |
| CUDA (PyTorch build) / cuDNN | 12.1 / 9.1 |
| transformers | 4.57.6 |
| numpy | 1.26.4 (numpy 2.x is not supported) |
| SAM 2 | 1.0, installed from [facebookresearch/sam2](https://github.com/facebookresearch/sam2) at commit `2b90b9f5ceec907a1c18123530e92e794ad901a4` |
| VGGT | 0.0.1, installed from [facebookresearch/vggt](https://github.com/facebookresearch/vggt) at commit `a288dd0f14786c93483e45524328726ab7b1b4ce` |

Linux should work: the code uses `pathlib` throughout and has no Windows-only dependency. It has
not been tested on Linux for this release.

**GPU memory.** The perception, scene-graph and reasoning stages ran on the 8 GB GPU listed
above. The optional Qwen2.5-VL-3B explanation layer is the largest model in the pipeline, and it
is off by default for benchmark evaluation (`eval.use_qwen: false`).

## 1. Python environment

```bash
conda create -n graphspar3d python=3.10 -y
conda activate graphspar3d

# PyTorch first, from the CUDA 12.1 wheel index
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# Remaining dependencies
pip install -r requirements.txt

# GraphSpaR3D itself (editable, so configs/ and checkpoints/ resolve relative to the clone)
pip install -e .
```

`environment.yml` describes the same environment for `conda env create -f environment.yml`.

## 2. SAM 2.1 and VGGT from source (pinned)

```bash
python tools/setup/clone_external.py --install
```

This does the same as the following manual steps:

```bash
mkdir external
git clone https://github.com/facebookresearch/sam2.git external/SAM2
git -C external/SAM2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
pip install -e external/SAM2            # the CUDA extension is optional; the Python fallback is used without it

git clone https://github.com/facebookresearch/vggt.git external/VGGT
git -C external/VGGT checkout a288dd0f14786c93483e45524328726ab7b1b4ce
pip install -e external/VGGT
```

If `vggt` is not importable, `graphspar3d.musep.models.vggt_adapter` also adds `external/VGGT` to
`sys.path` automatically.

## 3. Model weights

All weights go under `checkpoints/`, which git ignores. To download them at the revisions used
for the paper, run:

```bash
python tools/setup/download_checkpoints.py           # add --qwen for the optional Qwen2.5-VL-3B
```

The expected layout:

```
checkpoints/
├── sam2/sam2.1_hiera_small.pt                  # SAM 2.1 Hiera-Small
├── vggt/                                       # Hugging Face cache for facebook/VGGT-1B
├── dinov2_vitb14/                              # facebook/dinov2-base (ViT-B/14, hidden size 768)
├── qwen/Qwen2.5-VL-3B/                         # optional, Qwen/Qwen2.5-VL-3B-Instruct
└── shape_classifier_best.pth                   # our shape head (see checkpoints/README.md)
```

The manual equivalent:

```bash
# SAM 2.1 Hiera-Small
curl -L -o checkpoints/sam2/sam2.1_hiera_small.pt --create-dirs \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt

# DINOv2 ViT-B/14 (revision used for the paper) and, optionally, Qwen2.5-VL-3B-Instruct
huggingface-cli download facebook/dinov2-base --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415 \
    --local-dir checkpoints/dinov2_vitb14
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct --local-dir checkpoints/qwen/Qwen2.5-VL-3B

# VGGT-1B (revision used for the paper; stored as a Hugging Face cache under checkpoints/vggt)
huggingface-cli download facebook/VGGT-1B --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 \
    --cache-dir checkpoints/vggt
```

The Qwen revision used for the paper was not recorded. Qwen only rephrases explanations and never
changes an answer.

> **DINOv2 size matters.** The shape head was trained on **ViT-B/14** features (768-d). A ViT-L
> checkpoint does not match the head. Older checkouts used `models/checkpoints/dinov2/`; that path
> is still accepted as a fallback.

The shape head can be trained from scratch with [training.md](training.md).

## 4. Check the installation

```bash
python tools/setup/validate_checkpoints.py      # reports which checkpoints were found
python -m pytest tests -q                        # unit/regression tests (CPU); see docs/testing.md
python tools/run_pipeline.py --image examples/images/clevr_sample_1.png --no_qwen
```

Most tests run without data or weights. Tests that need CLEVR data or a saved pipeline run skip
themselves when those are missing.

## Configuration and paths

- All settings live in `configs/*.yaml`. `configs/clevr_spatialocc_10k.yaml` is the benchmark
  configuration used for the paper, and `configs/pipeline.yaml` and `configs/models.yaml` hold
  the defaults.
- Relative paths in the configs (data, checkpoints, outputs) resolve against the **project root**,
  the folder that contains `graphspar3d/`. Set `GRAPHSPAR3D_ROOT=/path/to/root` to keep data and
  weights somewhere else.
