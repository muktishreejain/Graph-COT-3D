"""Project-root resolution.

Relative paths in ``configs/*.yaml`` (checkpoints, datasets, outputs) are resolved against
:data:`PROJECT_ROOT`. By default this is the repository root (the parent of the ``graphspar3d``
package directory, which is correct for ``pip install -e .``). Set the ``GRAPHSPAR3D_ROOT``
environment variable to point at another directory that holds ``configs/``, ``checkpoints/`` and
``data/``.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(
    os.environ.get("GRAPHSPAR3D_ROOT", Path(__file__).resolve().parents[1])
).resolve()

__all__ = ["PROJECT_ROOT"]
