"""Tests for data quality module: missingness classification, outliers."""
import numpy as np
import pandas as pd
import pytest

from lifeline.data.quality import (
    AdvancedOutlierHandler,
    DataTypeCorrector,
    FeatureFilter,
    SmartMissingHandler,
    classify_missingness,
    detect_mnar,
)


def test_mnar_detected_when_missingness_correlated():
    rng = np.random.default_rng(0)
    n = 300
    income = rng.normal(50_000, 15_000, n)
    reported = income.copy().astype(float)
    reported[income < 40_000] = np.nan
    df = pd.DataFrame({"income": income, "income_reported": reported,
                       "age": rng.integers(18, 80, n).astype(float)})
    results = {r.column: r for r in classify_missingness(df, mnar_threshold=0.1)}
    assert results["income_reported"].mechanism == "MNAR"


def test_mcar_or_mar_for_random_missingness():
    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    df.loc[rng.choice(n, 60, replace=False), "b"] = np.nan
    results = {r.column: r for r in classify_missingness(df)}
    assert results["b"].mechanism in ("MCAR", "MAR")


def test_detect_mnar_alias_returns_only_mnar():
    rng = np.random.default_rng(0)
    n = 300
    income = rng.normal(50_000, 15_000, n)
    reported = income.copy().astype(float)
    reported[income < 40_000] = np.nan
    df = pd.DataFrame({"income": income, "income_reported": reported})
    mnar_only = detect_mnar(df, correlation_threshold=0.1)
    assert all(r.mechanism == "MNAR" for r in mnar_only)


def test_mar_skipped_when_too_few_missing_rows():
    rng = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame({
        "a": rng.normal(0, 1, n),
        "b": rng.normal(0, 1, n),
        "c": rng.normal(0, 1, n),
    })
    df.loc[:4, "c"] = np.nan
    results = {r.column: r for r in classify_missingness(df)}
    assert results["c"].mechanism in ("MCAR", "MNAR")
    assert results["c"].mar_auc == 0.0


def test_mar_skipped_when_missingness_rate_too_low():
    rng = np.random.default_rng(4)
    n = 500
    df = pd.DataFrame({
        "a": rng.normal(0, 1, n),
        "b": rng.normal(0, 1, n),
        "c": rng.normal(0, 1, n),
    })
    df.loc[:4, "c"] = np.nan
    results = {r.column: r for r in classify_missingness(df)}
    assert results["c"].mar_auc == 0.0


def test_imputation_leaves_no_nans():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "x": rng.normal(0, 1, 100),
        "y": rng.choice(["a", "b", "c"], 100),
        "target": rng.integers(0, 2, 100).astype(float),
    })
    df.loc[rng.choice(100, 20, replace=False), "x"] = np.nan
    df.loc[rng.choice(100, 10, replace=False), "y"] = np.nan

    handler = SmartMissingHandler(target_col="target")
    result, report = handler.fit_transform(df)
    assert result.drop(columns=["target"]).isna().sum().sum() == 0


def test_mnar_flag_action_adds_indicator_column():
    rng = np.random.default_rng(3)
    n = 200
    income = rng.normal(50_000, 10_000, n)
    reported = income.copy().astype(float)
    reported[income < 42_000] = np.nan
    df = pd.DataFrame({"income": income, "income_reported": reported})

    handler = SmartMissingHandler(mnar_action="flag", mnar_correlation_threshold=0.1)
    handler.fit(df)
    if "income_reported" in handler.mnar_cols_:
        result = handler.transform(df)
        assert "income_reported_missing" in result.columns
        assert "income_reported" not in result.columns


def test_large_target_drop_warns():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x": rng.normal(0, 1, 100), "target": [np.nan] * 40 + [1.0] * 60})
    handler = SmartMissingHandler(target_col="target", max_drop_pct=5.0)
    with pytest.warns(UserWarning, match="missing"):
        handler.fit(df)


def test_flag_action_adds_indicator():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"x": np.concatenate([rng.normal(0, 1, 95), [100.0, -100.0, 99.0, -99.0, 98.0]])})
    handler = AdvancedOutlierHandler(method="iqr", action="flag")
    result, _ = handler.fit_transform(df)
    assert "x_is_outlier" in result.columns
    assert result["x_is_outlier"].sum() > 0


def test_cap_action_clips_values():
    df = pd.DataFrame({"x": [1.0] * 95 + [1000.0] * 5})
    handler = AdvancedOutlierHandler(method="iqr", action="cap")
    result, _ = handler.fit_transform(df)
    assert result["x"].max() < 1000.0


def test_high_outlier_pct_warns():
    rng = np.random.default_rng(6)
    # Tight cluster with 8% extreme outliers — enough to exceed max_removal_pct=5%
    base = rng.normal(0, 0.5, 92)
    outliers = np.array([50.0, -50.0, 60.0, -60.0, 70.0, -70.0, 80.0, -80.0])
    df = pd.DataFrame({"x": np.concatenate([base, outliers])})
    handler = AdvancedOutlierHandler(method="iqr", action="flag", max_removal_pct=5.0)
    with pytest.warns(UserWarning, match="outliers"):
        handler.fit(df)


def test_numeric_conversion():
    df = pd.DataFrame({"x": ["1.0", "2.5", "3.0", "bad", "4.0"] * 20})
    corrector = DataTypeCorrector(threshold=0.7)
    corrector.fit(df)
    assert "x" in corrector.numeric_cols
    assert "bad" in corrector.conversion_failures_.get("x", [])


def test_no_conversion_below_threshold():
    df = pd.DataFrame({"x": ["a", "b", "c", "1", "2"] * 20})
    corrector = DataTypeCorrector(threshold=0.8)
    corrector.fit(df)
    assert "x" not in corrector.numeric_cols


def test_constant_column_dropped():
    df = pd.DataFrame({"a": [1] * 50, "b": range(50)})
    result = FeatureFilter().fit_transform(df)
    assert "a" not in result.columns
    assert "b" in result.columns
