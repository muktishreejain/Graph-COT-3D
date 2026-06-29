# Quick Start

## Prerequisites

- Windows 10/11 or Linux with NVIDIA GPU (CUDA 12.1 recommended)
- Python 3.10
- ~20 GB disk for models + CLEVR val split

## 1. Environment

```powershell
conda env create -f environment.yml
conda activate finalfullcode
```

## 2. External repos

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup/clone_external.ps1
```

## 3. Checkpoints

Follow [CHECKPOINTS.md](CHECKPOINTS.md), then:

```powershell
python scripts/setup/validate_checkpoints.py
```

## 4. One image

```powershell
python run_pipeline.py --image samples/CLEVR_val_000000.png --device cuda --skip_phases_06_09
```

Outputs appear under `outputs/run_*/`.

## 5. CLEVR val (after placing data — see DATASET_SETUP.md)

```powershell
python evaluate_clevr_questions.py --dataset clevr --split val --limit_images 5
```
