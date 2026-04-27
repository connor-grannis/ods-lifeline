"""Cohort selection logic."""
from __future__ import annotations

import pandas as pd

from lifeline.common.exceptions import CohortTooSmall

MIN_COHORT_SIZE = 100


def select_cohort(
    df: pd.DataFrame,
    min_age: int = 18,
    exclude_prior_transplant: bool = True,
    exclude_multi_organ: bool = True,
) -> pd.DataFrame:
    mask = df["age_at_listing"] >= min_age
    if exclude_prior_transplant and "prior_transplant" in df.columns:
        mask &= ~df["prior_transplant"].fillna(False)
    if exclude_multi_organ and "multi_organ_listing" in df.columns:
        mask &= ~df["multi_organ_listing"].fillna(False)
    cohort = df[mask].copy()
    if len(cohort) < MIN_COHORT_SIZE:
        raise CohortTooSmall(f"Cohort has only {len(cohort)} patients (min {MIN_COHORT_SIZE})")
    return cohort
