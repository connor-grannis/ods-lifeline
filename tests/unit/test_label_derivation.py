"""Tests for label derivation."""
import pandas as pd
import pytest

from lifeline.data.label import derive_labels


@pytest.fixture
def base_row():
    return {
        "patient_id": "p1",
        "listing_date": pd.Timestamp("2020-01-01"),
        "death_date_ehr": None,
        "death_date_registry": None,
        "death_date_ssdi": None,
        "transplant_date": None,
        "removal_date": None,
        "last_follow_up_date": None,
    }


def test_death_event(base_row):
    base_row["death_date_ehr"] = "2020-06-01"
    df = pd.DataFrame([base_row])
    result = derive_labels(df)
    assert result.iloc[0]["event"] == 1
    assert result.iloc[0]["event_time"] == pytest.approx(152, abs=1)


def test_censor_on_transplant(base_row):
    base_row["transplant_date"] = "2021-03-01"
    df = pd.DataFrame([base_row])
    result = derive_labels(df)
    assert result.iloc[0]["event"] == 0


def test_max_followup_cap(base_row):
    base_row["death_date_ehr"] = "2030-01-01"
    df = pd.DataFrame([base_row])
    result = derive_labels(df)
    assert result.iloc[0]["event_time"] == 1825


def test_death_timestamp_precedence(base_row):
    base_row["death_date_ehr"] = "2020-03-01"
    base_row["death_date_registry"] = "2020-06-01"
    df = pd.DataFrame([base_row])
    result = derive_labels(df)
    assert result.iloc[0]["event_time"] == pytest.approx(60, abs=1)
