# Installation

## Conda (recommended)

```powershell
conda env create -f environment.yml
conda activate finalfullcode
```

## Pip-only alternative

```powershell
conda create -n final_full python=3.10 -y
conda activate final_full
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## External model code

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup/clone_external.ps1
```

SAM 2.1 is also installed via `pip install sam-2` (recommended on Windows).

## Verify

```powershell
python scripts/setup/validate_checkpoints.py
python -m pytest tests/ -q --ignore=tests/test_clevr_regression.py
```
