"""Tests for patient-level splits."""
import pandas as pd
import pytest

from lifeline.data.splits import patient_split


@pytest.fixture
def cohort():
    return pd.DataFrame({"patient_id": [f"p{i}" for i in range(100)]})


def test_no_patient_leaks_across_splits(cohort):
    result = patient_split(cohort)
    for split_a, split_b in [("train", "val"), ("train", "test"), ("val", "test")]:
        a = set(result[result["split"] == split_a]["patient_id"])
        b = set(result[result["split"] == split_b]["patient_id"])
        assert a.isdisjoint(b), f"Patient leak between {split_a} and {split_b}"


def test_split_ratios_approx(cohort):
    result = patient_split(cohort, ratios=(0.7, 0.15, 0.15))
    counts = result["split"].value_counts()
    assert 65 <= counts["train"] <= 75
    assert 10 <= counts["val"] <= 20
    assert 10 <= counts["test"] <= 20


def test_reproducible(cohort):
    r1 = patient_split(cohort, seed=42)
    r2 = patient_split(cohort, seed=42)
    assert (r1["split"].values == r2["split"].values).all()
