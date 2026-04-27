"""Time-series windowing, aggregation, and masking."""
from __future__ import annotations

import pandas as pd

from lifeline.features.base import FeatureBuilder


class TimeseriesAggregator(FeatureBuilder):
    name = "timeseries_agg"
    version = "1"

    def __init__(
        self,
        value_col: str,
        ts_col: str,
        cutoff_col: str,
        window_days: int,
        aggs: list[str] | None = None,
    ):
        self.value_col = value_col
        self.ts_col = ts_col
        self.cutoff_col = cutoff_col
        self.window_days = window_days
        self.aggs = aggs or ["last", "mean", "min", "max"]

    def fit(self, df: pd.DataFrame) -> "TimeseriesAggregator":
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cutoff = df[self.cutoff_col]
        window_start = cutoff - pd.Timedelta(days=self.window_days)
        mask = (df[self.ts_col] <= cutoff) & (df[self.ts_col] >= window_start)
        windowed = df[mask].groupby("patient_id")[self.value_col]
        result = windowed.agg(self.aggs)
        result.columns = [f"{self.value_col}_{a}_{self.window_days}d" for a in self.aggs]
        return result.reset_index()
