# install_windows.ps1
# ====================
# Full Windows 11 install script for FINAL_FULL_PIPELINE Phase 1.
# Run from the FINAL_FULL_PIPELINE/ directory:
#   powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
#
# Prerequisites (install manually first):
#   1. Miniconda/Anaconda (https://docs.conda.io/en/latest/miniconda.html)
#   2. Git for Windows    (https://git-scm.com/download/win)
#   3. NVIDIA driver 535+ (https://www.nvidia.com/Download/index.aspx)
#   4. CUDA Toolkit 12.1+ (https://developer.nvidia.com/cuda-toolkit-archive) — needed for native builds

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$EnvName = "final_full_pipeline"
$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$CheckpointsDir = Join-Path $ProjectRoot "checkpoints"

Write-Host ""
Write-Host "========================================================"
Write-Host "  FINAL_FULL_PIPELINE — Windows Installation"
Write-Host "========================================================"
Write-Host "  Project root : $ProjectRoot"
Write-Host "  Conda env    : $EnvName"
Write-Host "========================================================"
Write-Host ""

# ── Verify conda ─────────────────────────────────────────────────────────────
try { conda --version | Out-Null } catch {
    Write-Error "conda not found. Install Miniconda from https://docs.conda.io"
    exit 1
}

# ── Create / activate conda env ───────────────────────────────────────────────
$EnvExists = (conda env list) -match $EnvName
if (-not $EnvExists) {
    Write-Host "[1/6] Creating conda environment '$EnvName' (Python 3.10) …"
    conda create -n $EnvName python=3.10 -y
} else {
    Write-Host "[1/6] Conda environment '$EnvName' already exists — skipping create."
}

Write-Host ""
Write-Host "[2/6] Installing PyTorch 2.5.1 with CUDA 12.1 …"
Write-Host "      (This may take several minutes on first install)"
conda run -n $EnvName pip install `
    torch==2.5.1 torchvision==0.20.1 `
    --index-url https://download.pytorch.org/whl/cu121 `
    --quiet

Write-Host ""
Write-Host "[3/6] Installing core requirements …"
conda run -n $EnvName pip install -r "$ProjectRoot\requirements.txt" --quiet

Write-Host ""
Write-Host "[4/6] Cloning external repositories …"
conda run -n $EnvName powershell -ExecutionPolicy Bypass `
    -File "$ScriptDir\clone_external.ps1"

Write-Host ""
Write-Host "[5/6] Downloading model checkpoints …"

# Create checkpoint dirs
$Ckpts = @(
    (Join-Path $CheckpointsDir "grounding_dino"),
    (Join-Path $CheckpointsDir "sam2"),
    (Join-Path $CheckpointsDir "vggt"),
    (Join-Path $CheckpointsDir "clip")
)
foreach ($d in $Ckpts) {
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d | Out-Null }
}

# Grounding DINO checkpoint
$GdinoCkpt = Join-Path $CheckpointsDir "grounding_dino\groundingdino_swint_ogc.pth"
if (-not (Test-Path $GdinoCkpt)) {
    Write-Host "  Downloading Grounding DINO Swin-T checkpoint …"
    $GdinoUrl = "https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth"
    try {
        Invoke-WebRequest -Uri $GdinoUrl -OutFile $GdinoCkpt -UseBasicParsing
        Write-Host "  ✓ groundingdino_swint_ogc.pth"
    } catch {
        Write-Warning "  Download failed: $_"
        Write-Warning "  Manual download: $GdinoUrl"
    }
} else {
    Write-Host "  ✓ groundingdino_swint_ogc.pth (already present)"
}

# SAM 2.1 checkpoint (hiera_small ~180 MB)
$Sam2Ckpt = Join-Path $CheckpointsDir "sam2\sam2.1_hiera_small.pt"
if (-not (Test-Path $Sam2Ckpt)) {
    Write-Host "  Downloading SAM 2.1 hiera_small checkpoint …"
    $Sam2Url = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"
    try {
        Invoke-WebRequest -Uri $Sam2Url -OutFile $Sam2Ckpt -UseBasicParsing
        Write-Host "  ✓ sam2.1_hiera_small.pt"
    } catch {
        Write-Warning "  Download failed: $_"
        Write-Warning "  Manual download: $Sam2Url"
    }
} else {
    Write-Host "  ✓ sam2.1_hiera_small.pt (already present)"
}

# VGGT and CLIP auto-download from HuggingFace on first use (no manual step needed)
Write-Host "  VGGT-1B and CLIP will auto-download from HuggingFace Hub on first run."

Write-Host ""
Write-Host "[6/6] Verifying installation …"
conda run -n $EnvName python -c "
import sys
print(f'Python: {sys.version}')

import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')

import transformers
print(f'transformers: {transformers.__version__}')

import networkx as nx
print(f'networkx: {nx.__version__}')

import numpy as np
print(f'numpy: {np.__version__}')

print()
print('Environment OK.')
"

Write-Host ""
Write-Host "========================================================"
Write-Host "  Installation complete!"
Write-Host ""
Write-Host "  Activate environment:"
Write-Host "    conda activate $EnvName"
Write-Host ""
Write-Host "  Run Phase 1 pipeline:"
Write-Host "    cd $ProjectRoot"
Write-Host "    python main.py --image path\to\image.png"
Write-Host ""
Write-Host "  Run individual stage tests:"
Write-Host "    python scripts\test_stage_01.py --image path\to\image.png --backend huggingface"
Write-Host ""
Write-Host "  Grounding DINO uses HuggingFace by default (no native build required)."
Write-Host "  Set grounding_dino.backend: native in configs/models.yaml only if"
Write-Host "  pip install -e external/GroundingDINO succeeded."
Write-Host "========================================================"
