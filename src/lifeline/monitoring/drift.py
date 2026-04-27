"""Drift detection wrappers (Evidently)."""
from __future__ import annotations

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report


def run_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_path: str,
) -> dict:
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html(output_path)
    result = report.as_dict()
    return result["metrics"][0]["result"]
