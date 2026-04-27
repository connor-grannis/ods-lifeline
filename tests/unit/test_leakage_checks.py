"""Tests for leakage detection."""
import pandas as pd
import pytest

from lifeline.common.exceptions import LeakageError
from lifeline.governance.leakage import check_forbidden_columns, check_temporal_leakage


def test_forbidden_column_raises():
    df = pd.DataFrame({"feature_a": [1], "death_date_ehr": ["2020-01-01"]})
    with pytest.raises(LeakageError, match="death_date_ehr"):
        check_forbidden_columns(df)


def test_clean_columns_pass():
    df = pd.DataFrame({"age": [45], "creatinine": [1.2]})
    check_forbidden_columns(df)


def test_temporal_leakage_raises():
    df = pd.DataFrame({
        "patient_id": ["p1"],
        "lab_ts": [pd.Timestamp("2020-06-01")],
        "prediction_date": [pd.Timestamp("2020-01-01")],
    })
    with pytest.raises(LeakageError):
        check_temporal_leakage(df, "lab_ts", "prediction_date")


def test_temporal_no_leakage():
    df = pd.DataFrame({
        "patient_id": ["p1"],
        "lab_ts": [pd.Timestamp("2019-12-01")],
        "prediction_date": [pd.Timestamp("2020-01-01")],
    })
    check_temporal_leakage(df, "lab_ts", "prediction_date")
