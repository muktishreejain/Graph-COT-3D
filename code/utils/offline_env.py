"""Enforce HuggingFace / transformers offline mode for Phase-1 runs."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def configure_offline_mode(enabled: bool = True) -> None:
    """
    Set environment variables that block HuggingFace Hub network access.

    Call this before any ``from_pretrained`` in offline validation or pipeline runs.
    """
    if not enabled:
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    logger.info("Offline mode enabled (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)")
