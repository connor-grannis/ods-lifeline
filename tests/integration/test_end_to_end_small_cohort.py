"""End-to-end smoke test on a tiny synthetic cohort."""
import numpy as np
import pandas as pd
import pytest

from lifeline.data.cohort import select_cohort
from lifeline.data.label import derive_labels
from lifeline.data.splits import patient_split


@pytest.fixture
def synthetic_cohort():
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame({
        "patient_id": [f"p{i}" for i in range(n)],
        "listing_id": [f"l{i}" for i in range(n)],
        "listing_date": pd.to_datetime("2020-01-01"),
        "age_at_listing": rng.integers(18, 80, n).astype(float),
        "prior_transplant": [False] * n,
        "multi_organ_listing": [False] * n,
        "death_date_ehr": [None if rng.random() > 0.3 else "2021-06-01"] * n,
        "transplant_date": [None] * n,
        "removal_date": [None] * n,
        "last_follow_up_date": ["2023-01-01"] * n,
    })


def test_full_cohort_label_split_pipeline(synthetic_cohort):
    cohort = select_cohort(synthetic_cohort)
    labeled = derive_labels(cohort)
    split = patient_split(labeled)

    assert "event" in split.columns
    assert "event_time" in split.columns
    assert set(split["split"].unique()) == {"train", "val", "test"}
    assert split["event_time"].min() >= 0
    assert split["event_time"].max() <= 1825
