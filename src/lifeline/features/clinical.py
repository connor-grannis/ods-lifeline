"""Clinical feature transforms: categorical encoding + datetime extraction."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


class CategoricalHandler:
    """Cardinality-tiered categorical encoding."""

    def __init__(
        self,
        target_col: str | None = None,
        max_categories: int = 15,
        top_n_categories: int = 10,
        min_frequency: float = 0.01,
        drop_first: bool = True,
    ):
        self.target_col = target_col
        self.max_categories = max_categories
        self.top_n_categories = top_n_categories
        self.min_frequency = min_frequency
        self.drop_first = drop_first

        self.onehot_cols: list[str] = []
        self.frequency_cols: dict[str, dict | str] = {}
        self.drop_cols: list[str] = []
        self.category_mappings: dict[str, list] = {}
        self.onehot_encoder: OneHotEncoder | None = None
        self.label_encoder: LabelEncoder | None = None

    def fit(self, df: pd.DataFrame) -> "CategoricalHandler":
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if self.target_col and self.target_col in cat_cols:
            cat_cols.remove(self.target_col)

        for col in cat_cols:
            n = df[col].nunique()
            if n <= 1:
                self.drop_cols.append(col)
            elif n == 2:
                self.frequency_cols[col] = "binary"
            elif n <= self.max_categories:
                self.onehot_cols.append(col)
            elif n <= 50:
                top = df[col].value_counts().nlargest(self.top_n_categories).index.tolist()
                self.category_mappings[col] = top
                self.onehot_cols.append(col)
            else:
                self.frequency_cols[col] = df[col].value_counts(normalize=True).to_dict()

        if self.onehot_cols:
            df_tmp = self._apply_grouping(df.copy())
            self.onehot_encoder = OneHotEncoder(
                drop="first" if self.drop_first else None,
                sparse_output=False,
                handle_unknown="ignore",
            )
            self.onehot_encoder.fit(df_tmp[self.onehot_cols])

        if self.target_col and self.target_col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[self.target_col]):
                self.label_encoder = LabelEncoder()
                self.label_encoder.fit(df[self.target_col])

        return self

    def _apply_grouping(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, top in self.category_mappings.items():
            if col in df.columns:
                df[col] = df[col].apply(lambda x: x if x in top else "Other")
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.drop(columns=[c for c in self.drop_cols if c in df.columns], errors="ignore")

        for col, enc in self.frequency_cols.items():
            if col not in df.columns:
                continue
            if enc == "binary":
                df[col] = LabelEncoder().fit_transform(df[col].astype(str))
            else:
                df[col] = df[col].map(enc).fillna(0)

        if self.onehot_cols and self.onehot_encoder:
            df = self._apply_grouping(df)
            cols = [c for c in self.onehot_cols if c in df.columns]
            if cols:
                encoded = self.onehot_encoder.transform(df[cols])
                names = self.onehot_encoder.get_feature_names_out(cols)
                df = df.drop(columns=cols)
                df = pd.concat(
                    [df, pd.DataFrame(encoded, columns=names, index=df.index)], axis=1
                )

        if self.target_col and self.label_encoder and self.target_col in df.columns:
            known = set(self.label_encoder.classes_)
            df[self.target_col] = df[self.target_col].apply(
                lambda x: x if x in known else self.label_encoder.classes_[0]
            )
            df[self.target_col] = self.label_encoder.transform(df[self.target_col])

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class DateTimeFeatureExtractor:
    """Extracts temporal features from datetime columns."""

    def __init__(self, extract_cyclical: bool = True, extract_time: bool = True):
        self.extract_cyclical = extract_cyclical
        self.extract_time = extract_time
        self.datetime_columns_: list[str] = []

    def fit(self, df: pd.DataFrame, datetime_columns: list[str] | None = None) -> "DateTimeFeatureExtractor":
        if datetime_columns is not None:
            self.datetime_columns_ = datetime_columns
            return self

        detected = list(df.select_dtypes(include=["datetime64"]).columns)
        for col in df.select_dtypes(include=["object"]).columns:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sample = pd.to_datetime(df[col].head(100), errors="coerce")
                if sample.notna().mean() > 0.8:
                    detected.append(col)
            except Exception:
                pass
        self.datetime_columns_ = detected
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.datetime_columns_:
            if col not in df.columns:
                continue
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    df[col] = pd.to_datetime(df[col], errors="coerce")

            dt = df[col].dt
            df[f"{col}_year"] = dt.year
            df[f"{col}_month"] = dt.month
            df[f"{col}_day"] = dt.day
            df[f"{col}_dayofweek"] = dt.dayofweek
            df[f"{col}_quarter"] = dt.quarter
            df[f"{col}_is_weekend"] = (dt.dayofweek >= 5).astype(int)
            df[f"{col}_is_month_start"] = dt.is_month_start.astype(int)
            df[f"{col}_is_month_end"] = dt.is_month_end.astype(int)

            if self.extract_time and ((dt.hour != 0).any() or (dt.minute != 0).any()):
                df[f"{col}_hour"] = dt.hour
                df[f"{col}_is_business_hours"] = ((dt.hour >= 9) & (dt.hour < 17)).astype(int)

            if self.extract_cyclical:
                df[f"{col}_month_sin"] = np.sin(2 * np.pi * dt.month / 12)
                df[f"{col}_month_cos"] = np.cos(2 * np.pi * dt.month / 12)
                df[f"{col}_dayofweek_sin"] = np.sin(2 * np.pi * dt.dayofweek / 7)
                df[f"{col}_dayofweek_cos"] = np.cos(2 * np.pi * dt.dayofweek / 7)

            df[f"{col}_days_since_epoch"] = (df[col] - pd.Timestamp("1970-01-01")).dt.days

        return df

    def fit_transform(self, df: pd.DataFrame, datetime_columns: list[str] | None = None) -> pd.DataFrame:
        return self.fit(df, datetime_columns).transform(df)
