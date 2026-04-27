"""Tests for feature window logic."""
import pandas as pd
import pytest

from lifeline.features.timeseries import TimeseriesAggregator


@pytest.fixture
def lab_df():
    return pd.DataFrame({
        "patient_id": ["p1"] * 5,
        "lab_ts": pd.to_datetime([
            "2020-01-01", "2020-02-01", "2020-03-01",
            "2019-06-01",
            "2020-07-01",
        ]),
        "creatinine": [1.0, 1.2, 1.5, 0.8, 2.0],
        "prediction_date": pd.to_datetime(["2020-04-01"] * 5),
    })


def test_window_excludes_future(lab_df):
    agg = TimeseriesAggregator("creatinine", "lab_ts", "prediction_date", window_days=180)
    result = agg.transform(lab_df)
    assert result["creatinine_max_180d"].iloc[0] == pytest.approx(1.5)


def test_window_excludes_old(lab_df):
    agg = TimeseriesAggregator("creatinine", "lab_ts", "prediction_date", window_days=180)
    result = agg.transform(lab_df)
    assert result["creatinine_min_180d"].iloc[0] == pytest.approx(1.0)
