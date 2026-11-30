"""Generic CSV + LaTeX table persistence."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_table(
    df: pd.DataFrame,
    name: str,
    out_dir: Path,
    caption: str = "",
    label: str = "",
    float_format: str = "%.4f",
) -> None:
    """Write ``df`` to ``<out_dir>/<name>.csv`` and ``<out_dir>/<name>.tex``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    tex_path = out_dir / f"{name}.tex"

    df.to_csv(csv_path, index=False, float_format=float_format)

    tex = df.to_latex(
        index=False,
        float_format=lambda x: float_format % x if isinstance(x, float) else str(x),
        caption=caption or None,
        label=label or None,
        escape=True,
    )
    tex_path.write_text(tex, encoding="utf-8")
