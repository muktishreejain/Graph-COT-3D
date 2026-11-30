"""Run the full GraphSpaR3D pipeline on a single image.

Example:
    python tools/run_pipeline.py --image examples/images/clevr_sample_1.png --device cuda \
        --question "Is there an object occluded by the purple cube?"

See ``python tools/run_pipeline.py --help`` for all options. Outputs are written to
``outputs/run_<timestamp>/`` (stage folders 01_masks ... 09_qwen plus a run summary).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graphspar3d.pipeline.end_to_end import main  # noqa: E402

if __name__ == "__main__":
    main()
