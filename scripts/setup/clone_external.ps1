# clone_external.ps1
# ==================
# Clones required external repositories into FinalFullCode/external/
# Run from the FinalFullCode/ directory:
#   powershell -ExecutionPolicy Bypass -File scripts\clone_external.ps1
#
# Requirements: git for Windows (https://git-scm.com/download/win)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $ScriptDir)
$ExternalDir = Join-Path $ProjectRoot "external"
$RevisionsFile = Join-Path $ExternalDir "REVISIONS.json"

Write-Host ""
Write-Host "========================================================"
Write-Host "  FinalFullCode — Clone External Repositories"
Write-Host "========================================================"
Write-Host ""

# Ensure external/ exists
if (-not (Test-Path $ExternalDir)) {
    New-Item -ItemType Directory -Path $ExternalDir | Out-Null
}

# Verify git is available
try {
    git --version | Out-Null
} catch {
    Write-Error "git not found. Install from https://git-scm.com/download/win"
    exit 1
}

# ── Repository definitions ────────────────────────────────────────────────────
$Repos = @(
    @{
        Name    = "GroundingDINO"
        Url     = "https://github.com/IDEA-Research/GroundingDINO.git"
        Tag     = $null   # Set to a tag/commit to pin (e.g. "v0.1.0")
    },
    @{
        Name    = "SAM2"
        Url     = "https://github.com/facebookresearch/sam2.git"
        Tag     = $null   # Will clone latest main; pin to release tag for reproducibility
    },
    @{
        Name    = "VGGT"
        Url     = "https://github.com/facebookresearch/vggt.git"
        Tag     = $null
    }
)

# ── Clone or update each repo ─────────────────────────────────────────────────
$RevData = Get-Content $RevisionsFile | ConvertFrom-Json

foreach ($repo in $Repos) {
    $TargetPath = Join-Path $ExternalDir $repo.Name
    Write-Host "── $($repo.Name) ──────────────────────────────────────"

    if (Test-Path (Join-Path $TargetPath ".git")) {
        Write-Host "  Already cloned — pulling latest …"
        Push-Location $TargetPath
        git pull --quiet
        Pop-Location
    } else {
        Write-Host "  Cloning $($repo.Url) …"
        if ($repo.Tag) {
            git clone --depth 1 --branch $repo.Tag $repo.Url $TargetPath
        } else {
            git clone --depth 1 $repo.Url $TargetPath
        }
    }

    # Record the commit hash
    Push-Location $TargetPath
    $commit = git rev-parse HEAD
    Pop-Location

    $RevData.$($repo.Name).commit   = $commit
    $RevData.$($repo.Name).installed = $false
    Write-Host "  Commit: $commit"
    Write-Host "  OK"
    Write-Host ""
}

# Write updated REVISIONS.json
$RevData | ConvertTo-Json -Depth 5 | Set-Content $RevisionsFile
Write-Host "REVISIONS.json updated."
Write-Host ""

# ── Optional: install GroundingDINO Python package ────────────────────────────
Write-Host "========================================================"
Write-Host "  Optional Native Package Installs"
Write-Host "========================================================"
Write-Host ""
Write-Host "  NOTE: Native GroundingDINO build often fails on Windows."
Write-Host "  Phase 1 uses HuggingFace by default (configs/models.yaml -> backend: huggingface)."
Write-Host "  Answer N unless you have VS 2022 Build Tools + CUDA Toolkit and need native."
Write-Host ""

$InstallGroundingDINO = Read-Host "Install GroundingDINO native package? (y/N)"
if ($InstallGroundingDINO -eq "y" -or $InstallGroundingDINO -eq "Y") {
    Write-Host "  Installing GroundingDINO …"
    Push-Location (Join-Path $ExternalDir "GroundingDINO")
    pip install -e . --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✓ GroundingDINO installed"
        $RevData.GroundingDINO.installed = $true
    } else {
        Write-Host "  ✗ GroundingDINO install failed — HF adapter will be used"
    }
    Pop-Location
}

$InstallVGGT = Read-Host "Install VGGT native package? (y/N)"
if ($InstallVGGT -eq "y" -or $InstallVGGT -eq "Y") {
    Write-Host "  Installing VGGT …"
    Push-Location (Join-Path $ExternalDir "VGGT")
    pip install -e . --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✓ VGGT installed"
        $RevData.VGGT.installed = $true
    } else {
        Write-Host "  ✗ VGGT install failed"
    }
    Pop-Location
}

Write-Host ""
Write-Host "  Installing SAM 2.1 via pip (recommended on Windows) …"
pip install sam-2 --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "  ✓ sam-2 installed"
    $RevData.SAM2.installed = $true
} else {
    Write-Host "  ✗ sam-2 pip install failed — HF adapter will be used"
}

# Final REVISIONS.json write
$RevData | ConvertTo-Json -Depth 5 | Set-Content $RevisionsFile

Write-Host ""
Write-Host "Done. External repos are in: $ExternalDir"
Write-Host ""
