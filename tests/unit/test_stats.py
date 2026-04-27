"""Tests for common/stats.py"""
import numpy as np
import pandas as pd
import pytest

from lifeline.common.stats import Stats


@pytest.fixture
def cohort():
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame({
        "patient_id": [f"p{i}" for i in range(n)],
        "age": rng.normal(55, 12, n),
        "creatinine": rng.exponential(1.5, n),
        "blood_type": rng.choice(["A", "B", "O", "AB"], n),
        "diagnosis": rng.choice(["ESRD", "PKD", "HTN"], n),
        "event_time": rng.exponential(500, n),
        "event": rng.integers(0, 2, n),
    })


def test_normality_normal_data(cohort):
    result = Stats(cohort).normality("age")
    assert result.test == "shapiro"
    assert result.is_normal


def test_normality_skewed_data(cohort):
    result = Stats(cohort).normality("creatinine")
    assert not result.is_normal


def test_normality_large_sample_uses_kstest():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(0, 1, 6000)})
    result = Stats(df).normality("x")
    assert result.test == "kstest"


def test_anova_returns_result(cohort):
    result = Stats(cohort).anova("diagnosis", "age")
    assert hasattr(result, "p_value")
    assert 0 <= result.p_value <= 1


def test_anova_pairwise_only_when_reject():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "group": ["A"] * 50 + ["B"] * 50,
        "value": np.concatenate([rng.normal(10, 1, 50), rng.normal(50, 1, 50)]),
    })
    result = Stats(df).anova("group", "value")
    assert result.reject_h0
    assert result.pairwise is not None


def test_anova_no_pairwise_when_not_rejected():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "group": ["A"] * 50 + ["B"] * 50,
        "value": rng.normal(10, 1, 100),
    })
    result = Stats(df).anova("group", "value")
    assert not result.reject_h0
    assert result.pairwise is None


def test_chi2_matrix_shape(cohort):
    cols = ["blood_type", "diagnosis"]
    matrix = Stats(cohort).chi2_matrix(cols)
    assert matrix.shape == (2, 2)


def test_chi2_matrix_diagonal_is_nan(cohort):
    cols = ["blood_type", "diagnosis"]
    matrix = Stats(cohort).chi2_matrix(cols)
    assert np.isnan(matrix.at["blood_type", "blood_type"])


def test_chi2_matrix_is_symmetric(cohort):
    cols = ["blood_type", "diagnosis"]
    matrix = Stats(cohort).chi2_matrix(cols)
    assert matrix.at["blood_type", "diagnosis"] == matrix.at["diagnosis", "blood_type"]


def test_correlation_matrix_diagonal_is_one(cohort):
    matrix = Stats(cohort).correlation_matrix(["age", "creatinine"], mask_insignificant=False)
    assert matrix.at["age", "age"] == pytest.approx(1.0)


def test_correlation_matrix_symmetric(cohort):
    matrix = Stats(cohort).correlation_matrix(["age", "creatinine"], mask_insignificant=False)
    assert matrix.at["age", "creatinine"] == pytest.approx(matrix.at["creatinine", "age"])


def test_correlation_matrix_spearman(cohort):
    matrix = Stats(cohort).correlation_matrix(["age", "creatinine"], method="spearman",
                                               mask_insignificant=False)
    assert matrix.at["age", "age"] == pytest.approx(1.0)


def test_find_outliers_returns_full_rows(cohort):
    result = Stats(cohort).find_outliers("creatinine")
    assert "age" in result.columns
    assert "creatinine" in result.columns


def test_find_outliers_all_above_upper_fence(cohort):
    result = Stats(cohort).find_outliers("creatinine")
    q1 = cohort["creatinine"].quantile(0.25)
    q3 = cohort["creatinine"].quantile(0.75)
    hi = q3 + 1.5 * (q3 - q1)
    lo = q1 - 1.5 * (q3 - q1)
    assert ((result["creatinine"] > hi) | (result["creatinine"] < lo)).all()


def test_find_outliers_empty_when_none():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 2.5, 1.5]})
    result = Stats(df).find_outliers("x")
    assert result.empty


def test_kruskal_wallis_returns_result(cohort):
    result = Stats(cohort).kruskal_wallis("diagnosis", "creatinine")
    assert 0 <= result.p_value <= 1


def test_kruskal_wallis_rejects_for_different_groups():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        "group": ["A"] * 50 + ["B"] * 50,
        "value": np.concatenate([rng.exponential(1, 50), rng.exponential(10, 50)]),
    })
    result = Stats(df).kruskal_wallis("group", "value")
    assert result.reject_h0


def test_log_rank_returns_result(cohort):
    pytest.importorskip("lifelines")
    result = Stats(cohort).log_rank("event_time", "event", "blood_type")
    assert 0 <= result.p_value <= 1
    assert set(result.group_summary.columns) == {"group", "n", "n_events", "median_time"}


def test_log_rank_rejects_for_different_groups():
    pytest.importorskip("lifelines")
    rng = np.random.default_rng(4)
    df = pd.DataFrame({
        "time": np.concatenate([rng.exponential(100, 100), rng.exponential(500, 100)]),
        "event": [1] * 200,
        "group": ["fast"] * 100 + ["slow"] * 100,
    })
    result = Stats(df).log_rank("time", "event", "group")
    assert result.reject_h0
