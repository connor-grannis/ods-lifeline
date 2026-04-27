"""Timestamp utilities — safe parsing, ordering, and cutoff enforcement."""
from __future__ import annotations

import pandas as pd


def first_valid(*timestamps: str | None) -> str | None:
    return next((t for t in timestamps if t is not None), None)


def to_days(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return max((end - start).days, 0.0)


def assert_no_future_leak(df: pd.DataFrame, feature_col: str, cutoff_col: str) -> None:
    leaks = df[df[feature_col] > df[cutoff_col]]
    if not leaks.empty:
        raise ValueError(
            f"Temporal leakage: {len(leaks)} rows where {feature_col} > {cutoff_col}"
        )
