"""Patient-level train/val/test splits (no patient leaks across splits)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_split(
    df: pd.DataFrame,
    date_col: str = "report_date",
    train_frac: float = 0.8,
) -> pd.DataFrame:
    """80/20 temporal split: sort by *date_col*, assign 'train' / 'test'.

    Returns a copy with a ``split`` column.  No stratification — preserves
    the natural temporal ordering so the test set represents future data.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], format="mixed")
    df = df.sort_values(date_col).reset_index(drop=True)
    cut = int(len(df) * train_frac)
    df["split"] = "train"
    df.loc[cut:, "split"] = "test"
    return df


def patient_split(
    df: pd.DataFrame,
    patient_id_col: str = "patient_id",
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Add a `split` column: train / val / test."""
    assert abs(sum(ratios) - 1.0) < 1e-6
    rng = np.random.default_rng(seed)
    patients = df[patient_id_col].unique()
    rng.shuffle(patients)
    n = len(patients)
    i1 = int(n * ratios[0])
    i2 = i1 + int(n * ratios[1])
    split_map = (
        {p: "train" for p in patients[:i1]}
        | {p: "val" for p in patients[i1:i2]}
        | {p: "test" for p in patients[i2:]}
    )
    df = df.copy()
    df["split"] = df[patient_id_col].map(split_map)
    return df
