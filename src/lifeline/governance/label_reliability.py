"""Label confidence scoring based on number of corroborating death sources."""
from __future__ import annotations

import pandas as pd


def score_label_reliability(
    df: pd.DataFrame,
    source_cols: list[str],
    min_sources: int = 2,
) -> pd.DataFrame:
    """Add a `label_confidence` column: 'high' if ≥ min_sources agree, else 'low'."""
    df = df.copy()
    df["_source_count"] = df[source_cols].notna().sum(axis=1)
    df["label_confidence"] = df["_source_count"].apply(
        lambda n: "high" if n >= min_sources else "low"
    )
    return df.drop(columns=["_source_count"])
