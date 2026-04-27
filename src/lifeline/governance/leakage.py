"""Leakage detection: feature availability checks and forbidden column guards."""
from __future__ import annotations

import pandas as pd

from lifeline.common.exceptions import LeakageError

FORBIDDEN_COLS = {
    "transplant_date",
    "death_date_ehr",
    "death_date_registry",
    "removal_reason",
}


def check_forbidden_columns(df: pd.DataFrame) -> None:
    found = FORBIDDEN_COLS & set(df.columns)
    if found:
        raise LeakageError(f"Forbidden columns present in feature matrix: {found}")


def check_temporal_leakage(
    df: pd.DataFrame,
    feature_ts_col: str,
    cutoff_col: str,
) -> None:
    leaks = df[df[feature_ts_col] > df[cutoff_col]]
    if not leaks.empty:
        raise LeakageError(
            f"{len(leaks)} rows: {feature_ts_col} is after {cutoff_col}"
        )
