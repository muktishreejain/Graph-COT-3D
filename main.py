import bootstrap  # noqa: F401
"""Compatibility shim — public entry point is ``run_pipeline.py``."""

from run_pipeline import main, run_pipeline

__all__ = ["main", "run_pipeline"]
