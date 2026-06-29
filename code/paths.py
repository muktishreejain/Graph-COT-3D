"""Repository path constants (import after bootstrap)."""

from __future__ import annotations

from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CODE_ROOT.parent
PROJECT_ROOT = REPO_ROOT  # backward-compatible alias
