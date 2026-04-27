#!/usr/bin/env python3
"""Temporal 80/20 train/test split on raw lifeline data.

Usage:
    python scripts/split_data.py [--input data/lifeline.csv] [--outdir data]

Outputs:
    {outdir}/train.csv
    {outdir}/test.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lifeline.data.splits import temporal_split


def main(input_path: str = "data/lifeline.csv", outdir: str = "data") -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = temporal_split(df, date_col="report_date", train_frac=0.8)

    train = df[df["split"] == "train"].drop(columns="split")
    test = df[df["split"] == "test"].drop(columns="split")

    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)

    # Verification
    assert train["report_date"].max() < test["report_date"].min(), "Temporal overlap!"
    assert set(train["case_id"]).isdisjoint(set(test["case_id"])), "case_id overlap!"

    print(f"Train: {len(train)} rows  ({train['report_date'].min()} → {train['report_date'].max()})")
    print(f"Test:  {len(test)} rows  ({test['report_date'].min()} → {test['report_date'].max()})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/lifeline.csv")
    parser.add_argument("--outdir", default="data")
    args = parser.parse_args()
    main(args.input, args.outdir)
