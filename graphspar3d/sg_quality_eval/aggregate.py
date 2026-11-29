"""Turn raw per-image result lists into the pandas DataFrames used for
tables, figures, and the summary-statistics reported in the results text.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import List

import numpy as np
import pandas as pd

from .consistency_eval import ConsistencyResult
from .executability_eval import ExecutabilityResult, FidelityResult
from .ged_eval import GEDResult
from .graph_stats_eval import GraphStatsResult


def ged_dataframe(results: List[GEDResult]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in results])
    return df.sort_values("image_id").reset_index(drop=True)


def ged_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """The paper-facing "Image | Nodes | Edges | GED" table (predicted-graph sizes)."""
    out = df[["image_id", "pred_nodes", "pred_edges", "ged"]].copy()
    out.columns = ["Image", "Nodes", "Edges", "GED"]
    return out


def ged_stats_summary(df: pd.DataFrame) -> dict:
    vals = df["ged"].to_numpy(dtype=float)
    return {
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "n": int(len(vals)),
    }


def ged_top_n(df: pd.DataFrame, n: int = 10, best: bool = True) -> pd.DataFrame:
    ordered = df.sort_values("ged", ascending=best)
    return ged_summary_table(ordered.head(n))


def consistency_dataframe(results: List[ConsistencyResult]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in results])
    return df.sort_values("image_id").reset_index(drop=True)


def consistency_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["image_id", "total_relations", "contradictions", "consistency_score"]].copy()
    out.columns = ["Image", "Total Relations", "Contradictions", "Consistency Score"]
    return out


def consistency_stats_summary(df: pd.DataFrame) -> dict:
    vals = df["consistency_score"].to_numpy(dtype=float)
    return {
        "mean": float(np.mean(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "n": int(len(vals)),
        "total_contradictions": int(df["contradictions"].sum()),
        "total_relations": int(df["total_relations"].sum()),
    }


def executability_dataframe(results: List[ExecutabilityResult]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in results])
    return df.sort_values("image_id").reset_index(drop=True)


def executability_reason_table(df: pd.DataFrame) -> pd.DataFrame:
    from .executability_eval import EXEC_SUCCESS, EXEC_MISSING_NODES, EXEC_MISSING_EDGES, EXEC_INVALID_TOPOLOGY

    order = [EXEC_SUCCESS, EXEC_MISSING_NODES, EXEC_MISSING_EDGES, EXEC_INVALID_TOPOLOGY]
    labels = {
        EXEC_SUCCESS: "Executable (success)",
        EXEC_MISSING_NODES: "Failure: missing nodes",
        EXEC_MISSING_EDGES: "Failure: missing edges",
        EXEC_INVALID_TOPOLOGY: "Failure: invalid topology",
    }
    total = len(df)
    counts = df["reason"].value_counts()
    rows = []
    for key in order:
        c = int(counts.get(key, 0))
        pct = (100.0 * c / total) if total else 0.0
        rows.append({"Reason": labels[key], "Count": c, "Percentage": pct})
    return pd.DataFrame(rows)


def fidelity_dataframe(results: List[FidelityResult]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in results])
    return df.sort_values("image_id").reset_index(drop=True)


def graph_stats_dataframe(results: List[GraphStatsResult]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(r) for r in results])
    return df.sort_values(["source", "image_id"]).reset_index(drop=True)


def graph_stats_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "num_nodes",
        "num_edges",
        "avg_degree",
        "density",
        "connected_components",
        "avg_shortest_path_length",
        "diameter",
        "clustering_coefficient",
    ]
    rows = []
    for source, group in df.groupby("source"):
        for col in metric_cols:
            vals = group[col].to_numpy(dtype=float)
            rows.append(
                {
                    "Source": "Predicted" if source == "pred" else "Ground Truth",
                    "Metric": col.replace("_", " ").title(),
                    "Mean": float(np.mean(vals)),
                    "Std": float(np.std(vals)),
                    "Min": float(np.min(vals)),
                    "Max": float(np.max(vals)),
                }
            )
    return pd.DataFrame(rows)
