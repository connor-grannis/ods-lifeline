"""Tests for clinical feature transforms and scaling."""
import numpy as np
import pandas as pd
import pytest

from lifeline.features.clinical import CategoricalHandler, DateTimeFeatureExtractor
from lifeline.features.scaling import FeatureScaler


def test_low_cardinality_onehot():
    df = pd.DataFrame({"blood_type": ["A", "B", "O", "AB"] * 25})
    handler = CategoricalHandler()
    result = handler.fit_transform(df)
    assert "blood_type" not in result.columns
    assert any("blood_type" in c for c in result.columns)


def test_high_cardinality_frequency_encoded():
    df = pd.DataFrame({"hospital": [f"h{i}" for i in range(100)] * 2})
    handler = CategoricalHandler()
    result = handler.fit_transform(df)
    assert "hospital" in result.columns
    assert pd.api.types.is_numeric_dtype(result["hospital"])


def test_medium_cardinality_groups_rare_as_other():
    cats = [f"cat{i}" for i in range(30)]
    df = pd.DataFrame({"dx": np.random.default_rng(0).choice(cats, 300)})
    handler = CategoricalHandler(top_n_categories=5)
    result = handler.fit_transform(df)
    assert "dx" not in result.columns


def test_constant_column_dropped():
    df = pd.DataFrame({"organ": ["kidney"] * 50, "age": range(50)})
    handler = CategoricalHandler()
    result = handler.fit_transform(df)
    assert "organ" not in result.columns


def test_unseen_category_in_transform_does_not_raise():
    train = pd.DataFrame({"blood_type": ["A", "B", "O"] * 10})
    test = pd.DataFrame({"blood_type": ["A", "B", "O", "AB"] * 5})
    handler = CategoricalHandler()
    handler.fit(train)
    result = handler.transform(test)
    assert result is not None


def test_datetime_features_created():
    df = pd.DataFrame({"listing_date": pd.date_range("2020-01-01", periods=50, freq="W")})
    extractor = DateTimeFeatureExtractor(extract_cyclical=True)
    result = extractor.fit_transform(df)
    for feat in ["listing_date_year", "listing_date_month", "listing_date_month_sin",
                 "listing_date_dayofweek_cos", "listing_date_is_weekend"]:
        assert feat in result.columns, f"Missing: {feat}"


def test_cyclical_features_bounded():
    df = pd.DataFrame({"d": pd.date_range("2020-01-01", periods=365, freq="D")})
    result = DateTimeFeatureExtractor().fit_transform(df)
    assert result["d_month_sin"].between(-1, 1).all()
    assert result["d_month_cos"].between(-1, 1).all()


def test_tree_model_no_scaling():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(100, 50, 100)})
    scaler = FeatureScaler(model_type="tree")
    result = scaler.fit_transform(df)
    pd.testing.assert_frame_equal(result[["a", "b"]], df[["a", "b"]])
    assert scaler.scaler is None


def test_linear_model_standardizes():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(100, 20, 200), "b": rng.normal(5, 1, 200)})
    scaler = FeatureScaler(model_type="linear", handle_skewness=False)
    result = scaler.fit_transform(df)
    assert abs(result["a"].mean()) < 0.1
    assert abs(result["a"].std() - 1.0) < 0.1


def test_nn_model_minmax():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.uniform(0, 100, 200)})
    scaler = FeatureScaler(model_type="nn", handle_skewness=False)
    result = scaler.fit_transform(df)
    assert result["a"].min() >= -0.01
    assert result["a"].max() <= 1.01


def test_skewed_feature_log_transformed():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"creatinine": rng.exponential(scale=2, size=300)})
    scaler = FeatureScaler(model_type="linear", handle_skewness=True, skew_threshold=0.5)
    scaler.fit(df)
    assert any(c == "creatinine" and m == "log" for c, m, _ in scaler.skewed_cols)


def test_transform_replays_fit_transforms():
    rng = np.random.default_rng(4)
    train = pd.DataFrame({"x": rng.exponential(2, 200)})
    test = pd.DataFrame({"x": rng.exponential(2, 50)})
    scaler = FeatureScaler(model_type="linear", handle_skewness=True, skew_threshold=0.5)
    scaler.fit(train)
    result = scaler.transform(test)
    assert not result["x"].isna().any()
