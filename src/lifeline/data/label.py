"""Time-to-event label derivation with timestamp precedence."""
from __future__ import annotations

import pandas as pd

from lifeline.common.time import first_valid, to_days

DEATH_COLS = ["death_date_ehr", "death_date_registry", "death_date_ssdi"]
CENSOR_COLS = ["transplant_date", "removal_date", "last_follow_up_date"]
MAX_FOLLOW_UP_DAYS = 1825


def derive_labels(
    df: pd.DataFrame,
    death_cols: list[str] = DEATH_COLS,
    censor_cols: list[str] = CENSOR_COLS,
    max_days: int = MAX_FOLLOW_UP_DAYS,
) -> pd.DataFrame:
    df = df.copy()

    def _resolve(row: pd.Series) -> tuple[float, int]:
        death_ts = first_valid(*[row.get(c) for c in death_cols])
        censor_ts = first_valid(*[row.get(c) for c in censor_cols])
        listing = row["listing_date"]
        if death_ts is not None:
            t = min(to_days(listing, pd.Timestamp(death_ts)), max_days)
            return t, 1
        if censor_ts is not None:
            t = min(to_days(listing, pd.Timestamp(censor_ts)), max_days)
            return t, 0
        return float(max_days), 0

    labels = df.apply(_resolve, axis=1, result_type="expand")
    df["event_time"] = labels[0]
    df["event"] = labels[1]
    return df
