"""Feature scaling and skewness transforms.

Model-type → scaler routing:
  tree                → no scaling
  nn / neural_network → MinMaxScaler [0, 1]
  linear / svm / knn  → StandardScaler, or RobustScaler if outliers detected
  auto                → same as linear
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    MinMaxScaler,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

_TREE_TYPES = {"tree", "rf", "random_forest", "xgboost", "lightgbm", "catboost", "decision_tree"}
_NN_TYPES = {"nn", "neural_network", "deep", "mlp"}
_LINEAR_TYPES = {"linear", "logistic", "ridge", "lasso", "elasticnet", "svm", "knn", "auto"}


class FeatureScaler:
    def __init__(
        self,
        model_type: str = "auto",
        exclude_cols: list[str] | None = None,
        handle_skewness: bool = True,
        skew_threshold: float = 1.0,
    ):
        self.model_type = model_type.lower()
        self.exclude_cols = set(exclude_cols or [])
        self.handle_skewness = handle_skewness
        self.skew_threshold = skew_threshold

        self.scaler = None
        self.numeric_cols: list[str] = []
        self.skewed_cols: list[tuple[str, str, float]] = []
        self._col_transformers: dict[str, PowerTransformer] = {}
        self.reasoning: list[str] = []

    def _has_outliers(self, df: pd.DataFrame, col: str) -> bool:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        return ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum() > 0.05 * len(df)

    def _apply_skew_transforms(self, df: pd.DataFrame, fitting: bool) -> pd.DataFrame:
        df = df.copy()
        if not self.handle_skewness or self.model_type in _TREE_TYPES:
            return df

        for col in self.numeric_cols:
            if col not in df.columns:
                continue

            if fitting:
                skew = df[col].skew()
                if abs(skew) <= self.skew_threshold:
                    continue
                if (df[col] > 0).all():
                    df[col] = np.log1p(df[col])
                    self.skewed_cols.append((col, "log", skew))
                    self.reasoning.append(f"{col}: log1p (skew={skew:.2f})")
                else:
                    pt = PowerTransformer(method="yeo-johnson", standardize=False)
                    df[[col]] = pt.fit_transform(df[[col]])
                    self._col_transformers[col] = pt
                    self.skewed_cols.append((col, "yeo-johnson", skew))
                    self.reasoning.append(f"{col}: Yeo-Johnson (skew={skew:.2f})")
            else:
                entry = next((e for e in self.skewed_cols if e[0] == col), None)
                if entry is None:
                    continue
                _, method, _ = entry
                if method == "log":
                    df[col] = np.log1p(df[col])
                elif method == "yeo-johnson" and col in self._col_transformers:
                    df[[col]] = self._col_transformers[col].transform(df[[col]])

        return df

    def fit(self, df: pd.DataFrame) -> "FeatureScaler":
        self.numeric_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in self.exclude_cols
        ]
        if not self.numeric_cols:
            self.reasoning.append("No numeric columns to scale.")
            return self

        df_t = self._apply_skew_transforms(df, fitting=True)

        if self.model_type in _TREE_TYPES:
            self.scaler = None
            self.reasoning.append("Tree model — no scaling applied.")
        elif self.model_type in _NN_TYPES:
            self.scaler = MinMaxScaler()
            self.reasoning.append("Neural network — MinMaxScaler [0, 1].")
        else:
            outlier_cols = [c for c in self.numeric_cols[:10] if c in df_t and self._has_outliers(df_t, c)]
            if outlier_cols:
                self.scaler = RobustScaler()
                self.reasoning.append(f"Outliers in {len(outlier_cols)} cols — RobustScaler.")
            else:
                self.scaler = StandardScaler()
                self.reasoning.append("StandardScaler (linear/distance model, clean data).")

        if self.scaler:
            cols = [c for c in self.numeric_cols if c in df_t.columns]
            self.scaler.fit(df_t[cols])

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._apply_skew_transforms(df, fitting=False)
        if self.scaler:
            cols = [c for c in self.numeric_cols if c in df.columns]
            df[cols] = self.scaler.transform(df[cols])
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def get_report(self) -> dict:
        return {
            "model_type": self.model_type,
            "scaler": type(self.scaler).__name__ if self.scaler else "none",
            "skewed_features": [
                {"column": c, "method": m, "original_skew": round(s, 2)}
                for c, m, s in self.skewed_cols
            ],
            "reasoning": self.reasoning,
        }
