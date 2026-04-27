"""Subgroup slice definitions for fairness evaluation."""
from __future__ import annotations

import pandas as pd

SLICES: dict[str, dict] = {
    "age_group": {
        "bins": [18, 40, 60, 75, 999],
        "labels": ["18-39", "40-59", "60-74", "75+"],
    },
    "sex": {},
    "race_ethnicity": {},
    "diagnosis_group": {},
    "blood_type": {},
}


def apply_slices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, cfg in SLICES.items():
        if col not in df.columns:
            continue
        if "bins" in cfg:
            df[f"{col}_slice"] = pd.cut(
                df[col], bins=cfg["bins"], labels=cfg["labels"], right=False
            )
    return df
