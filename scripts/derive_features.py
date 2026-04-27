#!/usr/bin/env python3
"""Derive all engineered features from a raw (or split) CSV.

Usage:
    python scripts/derive_features.py --input data/train.csv --output data/train_features.csv
    python scripts/derive_features.py --input data/test.csv  --output data/test_features.csv

The transforms mirror those recorded in notebooks/01_data_dictionary.ipynb
and are applied identically to train and test sets.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lifeline.data.quality import DataTypeCorrector


# ---------------------------------------------------------------------------
# Individual transform functions
# ---------------------------------------------------------------------------

def correct_types(df: pd.DataFrame) -> pd.DataFrame:
    """Auto-convert date strings and numeric strings."""
    dtc = DataTypeCorrector(threshold=0.25)
    return dtc.fit_transform(df)


def recode_values(df: pd.DataFrame) -> pd.DataFrame:
    """Map coded values to readable labels."""
    for col in ("mi_history", "current_cigarette_use", "current_alcohol_use"):
        if col in df.columns:
            df[col] = df[col].map({"N": "No", "Y": "Yes", "U": "Unknown"})

    for col in ("bloodinfection", "urineinfection", "lunginfection", "otherinfection"):
        if col in df.columns:
            df[col] = df[col].map({0: False, 1: True})

    if "sex" in df.columns:
        df["sex"] = df["sex"].map({"M": 1, "F": 0})

    if "insulin_dependence" in df.columns:
        order = ["UNKNOWN", "1 - 5", "4", "5", "6 - 10", "GREATER THAN 10"]
        df["insulin_dependence"] = df["insulin_dependence"].astype(
            pd.CategoricalDtype(categories=order, ordered=True)
        )
    return df


def parse_age(df: pd.DataFrame) -> pd.DataFrame:
    """Parse age_value string into numeric age_at_listing (years)."""
    def _parse(val):
        if pd.isna(val):
            return np.nan
        parts = str(val).strip().split()
        if len(parts) == 2:
            n = float(parts[0])
            unit = parts[1].upper()
            if unit == "M":
                return round(n / 12, 2)
            if unit == "D":
                return round(n / 365, 2)
        return float(parts[0])

    if "age_value" in df.columns:
        df["age_at_listing"] = df["age_value"].apply(_parse)
    return df


def derive_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive all time-delta features from datetime columns."""
    dt_cols = [
        "report_date", "admission_date_time", "extubation_date_time",
        "authorization_date_time", "crossclamp_date_time",
        "clinical_trigger_met_on",
    ]
    for col in dt_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    def _hrs(a, b):
        return (df[a] - df[b]).dt.total_seconds() / 3600

    if {"report_date", "admission_date_time"} <= set(df.columns):
        df["time_to_death_hrs"] = _hrs("report_date", "admission_date_time")

    if {"extubation_date_time", "admission_date_time"} <= set(df.columns):
        df["time_to_extubation_hrs"] = _hrs("extubation_date_time", "admission_date_time")

    if {"report_date", "extubation_date_time"} <= set(df.columns):
        df["survival_after_extubation_hrs"] = _hrs("report_date", "extubation_date_time")

    if {"authorization_date_time", "admission_date_time"} <= set(df.columns):
        df["time_to_authorization_hrs"] = _hrs("authorization_date_time", "admission_date_time")

    if {"crossclamp_date_time", "admission_date_time"} <= set(df.columns):
        df["time_to_crossclamp_hrs"] = _hrs("crossclamp_date_time", "admission_date_time")

    if {"crossclamp_date_time", "report_date"} <= set(df.columns):
        df["warm_ischemia_time_hrs"] = _hrs("crossclamp_date_time", "report_date")
        df["warm_ischemia_time_min"] = df["warm_ischemia_time_hrs"] * 60

    if "crossclamp_date_time" in df.columns:
        df["warm_ischemia_occurred"] = df["crossclamp_date_time"].notna().astype(int)

    if {"report_date", "authorization_date_time"} <= set(df.columns):
        df["authorization_to_death_hrs"] = _hrs("report_date", "authorization_date_time")

    if {"report_date", "clinical_trigger_met_on"} <= set(df.columns):
        df["clinical_trigger_to_death_hrs"] = _hrs("report_date", "clinical_trigger_met_on")

    # 30-min buckets for survival after extubation
    if "survival_after_extubation_hrs" in df.columns:
        max_hrs = df["survival_after_extubation_hrs"].max()
        if pd.notna(max_hrs) and max_hrs > 0:
            bins = np.arange(0, max_hrs + 0.5, 0.5)
            labels = [f"{b:.1f}-{b + 0.5:.1f}" for b in bins[:-1]]
            df["survival_after_extubation_bucket"] = pd.cut(
                df["survival_after_extubation_hrs"], bins=bins, labels=labels, ordered=True,
            )

    return df


def derive_clinical_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Bin BMI, ejection fraction, GCS, creatinine into clinical categories."""
    if "bmi" in df.columns:
        df["bmi_category"] = pd.cut(
            df["bmi"],
            bins=[0, 18.5, 25, 30, 35, 40, float("inf")],
            labels=["Underweight", "Normal", "Overweight", "Obese I", "Obese II", "Obese III"],
        )

    if "serum_creatinine" in df.columns:
        df["creatinine_flag"] = (df["serum_creatinine"] > 1.5).astype("Int64")

    if "ejection_fraction" in df.columns:
        df["ef_category"] = pd.cut(
            df["ejection_fraction"],
            bins=[0, 30, 40, 55, 100],
            labels=["Severely reduced", "Moderately reduced", "Mildly reduced", "Normal"],
        )

    if "gcs_at_time_of_referral" in df.columns:
        df["gcs_category"] = pd.cut(
            df["gcs_at_time_of_referral"],
            bins=[2, 8, 12, 15],
            labels=["Severe", "Moderate", "Mild"],
        )

    return df


def derive_organ_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Binary organ/outcome flags."""
    if "organs_transplanted" in df.columns:
        df["any_organ_transplanted"] = (df["organs_transplanted"] > 0).astype("Int64")
        df["multi_organ_donor"] = (df["organs_transplanted"] > 1).astype("Int64")

    if "crossclamp_date_time" in df.columns:
        df["crossclamp_occurred"] = df["crossclamp_date_time"].notna().astype(int)

    return df


def derive_demographic_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Age group bins."""
    if "age_at_listing" in df.columns:
        df["age_group"] = pd.cut(
            df["age_at_listing"],
            bins=[0, 18, 40, 60, float("inf")],
            labels=["Pediatric", "Young adult", "Middle-aged", "Older"],
        )
    return df


def derive_composites(df: pd.DataFrame) -> pd.DataFrame:
    """Infection and substance-use composite features."""
    inf_cols = ["bloodinfection", "urineinfection", "lunginfection", "otherinfection"]
    present = [c for c in inf_cols if c in df.columns]
    if present:
        inf_df = df[present].apply(lambda c: c.map({True: 1, False: 0, "True": 1, "False": 0}))
        df["any_infection"] = (inf_df.sum(axis=1) > 0).where(inf_df.notna().any(axis=1)).astype("Int64")
        df["infection_count"] = inf_df.sum(axis=1).where(inf_df.notna().any(axis=1)).astype("Int64")

    sub_cols = ["current_cocaine_use", "current_other_drug_use",
                "current_cigarette_use", "current_alcohol_use"]
    present = [c for c in sub_cols if c in df.columns]
    if present:
        sub_df = df[present].apply(lambda c: (c == "Yes").astype(int))
        df["any_current_substance_use"] = (sub_df.sum(axis=1) > 0).where(
            df[present].notna().any(axis=1)
        ).astype("Int64")

    return df


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def derive_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full feature-engineering pipeline in order."""
    df = df.copy()
    df = correct_types(df)
    df = recode_values(df)
    df = parse_age(df)
    df = derive_time_features(df)
    df = derive_clinical_bins(df)
    df = derive_organ_flags(df)
    df = derive_demographic_bins(df)
    df = derive_composites(df)
    return df


def main(input_path: str, output_path: str) -> None:
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows from {input_path}")

    df = derive_all_features(df)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows × {len(df.columns)} cols → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to input CSV (e.g. data/train.csv)")
    parser.add_argument("--output", required=True, help="Path to output CSV (e.g. data/train_features.csv)")
    args = parser.parse_args()
    main(args.input, args.output)
