"""Data quality: type correction, missingness (with MCAR/MAR/MNAR classification),
outlier handling.

Ported and adapted from AutoCleanML (MIT License).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PowerTransformer


MissingnessType = Literal["MCAR", "MAR", "MNAR", "no_missing"]


@dataclass
class MissingnessResult:
    column: str
    missing_count: int
    missing_pct: float
    mechanism: MissingnessType
    mnar_correlated_with: list[str]
    mnar_max_r: float
    mar_predictable: bool
    mar_auc: float
    mar_predictors: list[str]
    littles_p: float | None
    note: str


def classify_missingness(
    df: pd.DataFrame,
    target_col: str | None = None,
    mnar_threshold: float = 0.2,
    mar_auc_threshold: float = 0.65,
    littles_alpha: float = 0.05,
) -> list[MissingnessResult]:
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != target_col
    ]
    results = []

    for col in df.columns:
        if col == target_col:
            continue
        n_missing = int(df[col].isna().sum())
        if n_missing == 0:
            continue

        missing_pct = round(100 * n_missing / len(df), 2)
        indicator = df[col].isna().astype(int)

        # Step 1: MNAR screen
        mnar_correlated, mnar_max_r = [], 0.0
        for other in numeric_cols:
            if other == col:
                continue
            observed = df[other].dropna()
            aligned = indicator.loc[observed.index]
            if aligned.nunique() < 2:
                continue
            try:
                r = abs(stats.pointbiserialr(aligned, observed)[0])
                if r > mnar_threshold:
                    mnar_correlated.append(other)
                mnar_max_r = max(mnar_max_r, r)
            except Exception:
                pass

        if mnar_correlated:
            mechanism: MissingnessType = "MNAR"
            note = (f"Missingness correlates (r>{mnar_threshold}) with observed "
                    f"values of: {mnar_correlated}. Imputation may be biased.")
            results.append(MissingnessResult(
                column=col, missing_count=n_missing, missing_pct=missing_pct,
                mechanism=mechanism,
                mnar_correlated_with=mnar_correlated, mnar_max_r=round(mnar_max_r, 3),
                mar_predictable=False, mar_auc=0.0, mar_predictors=[],
                littles_p=None, note=note,
            ))
            continue

        # Step 2: MAR screen
        predictors = [
            c for c in numeric_cols
            if c != col and df[c].isna().sum() == 0
        ]
        mar_auc, mar_predictors = 0.0, []
        n_missing_rows = int(indicator.sum())
        min_required = max(30, len(predictors) * 10)
        missing_rate = n_missing_rows / len(df)
        mar_skipped_reason: str | None = None
        if len(predictors) < 2:
            mar_skipped_reason = "fewer than 2 fully-observed predictor columns"
        elif n_missing_rows < min_required:
            mar_skipped_reason = (f"too few missing rows ({n_missing_rows}) for "
                                  f"{len(predictors)} predictors (need ≥{min_required})")
        elif missing_rate < 0.02:
            mar_skipped_reason = (f"missingness rate too low ({missing_rate:.1%})")
        if mar_skipped_reason is None:
            try:
                from sklearn.model_selection import cross_val_score
                X = df[predictors].values
                y = indicator.values
                auc_scores = cross_val_score(
                    LogisticRegression(max_iter=200, random_state=0,
                                       class_weight="balanced"),
                    X, y, cv=3, scoring="roc_auc",
                )
                mar_auc = float(np.mean(auc_scores))
                if mar_auc > mar_auc_threshold:
                    mar_predictors = predictors
            except Exception:
                pass

        mar_predictable = mar_auc > mar_auc_threshold
        if mar_predictable:
            mechanism = "MAR"
            note = (f"Missingness is predictable from observed columns "
                    f"(AUC={mar_auc:.2f}). Standard imputation is valid.")
        else:
            littles_p: float | None = None
            try:
                from pyampute.exploration.mcar_statistical_tests import MCARTest
                test = MCARTest(method="little")
                littles_p = float(test.little_mcar_test(df[[col] + predictors]))
            except Exception:
                pass

            mechanism = "MCAR"
            skipped = f" MAR test skipped: {mar_skipped_reason}." if mar_skipped_reason else ""
            note = (
                f"No evidence of MNAR or MAR.{skipped} "
                + (f"Little's test p={littles_p:.3f} ({'supports' if littles_p and littles_p > littles_alpha else 'inconclusive'} MCAR)."
                   if littles_p is not None else "Little's test unavailable (pip install pyampute).")
            )

        results.append(MissingnessResult(
            column=col, missing_count=n_missing, missing_pct=missing_pct,
            mechanism=mechanism,
            mnar_correlated_with=[], mnar_max_r=round(mnar_max_r, 3),
            mar_predictable=mar_predictable, mar_auc=round(mar_auc, 3),
            mar_predictors=mar_predictors,
            littles_p=littles_p, note=note,
        ))

    return sorted(results, key=lambda r: r.missing_pct, reverse=True)


def littles_mcar_test(
    df: pd.DataFrame,
    alpha: float = 0.05,
) -> dict:
    """Run Little's MCAR test on *df* and return a result dict.

    Args:
        df: DataFrame to test. Must contain at least one column with missing
            values; columns without missing values are included as context.
        alpha: Significance level for the MCAR conclusion (default 0.05).

    Returns:
        Dict with keys ``p_value`` (float | None), ``conclusion`` (str), and
        ``note`` (str).  ``p_value`` is None if the test could not run (e.g.
        no missing values, or pyampute unavailable).
    """
    n_missing = int(df.isna().sum().sum())
    if n_missing == 0:
        return {
            "p_value": None,
            "conclusion": "No missing values — test not applicable.",
            "note": "All values present.",
        }
    try:
        from pyampute.exploration.mcar_statistical_tests import MCARTest
        test = MCARTest(method="little")
        p = float(test.little_mcar_test(df))
        if p > alpha:
            conclusion = f"Fail to reject MCAR (p={p:.4f} > {alpha}). Data is likely MCAR."
        else:
            conclusion = f"Reject MCAR (p={p:.4f} ≤ {alpha}). Data may be MAR or MNAR."
        return {"p_value": p, "conclusion": conclusion, "note": "Little's MCAR test via pyampute."}
    except Exception as e:
        return {
            "p_value": None,
            "conclusion": "Test could not run.",
            "note": str(e),
        }


def detect_mnar(
    df: pd.DataFrame,
    target_col: str | None = None,
    correlation_threshold: float = 0.2,
) -> list[MissingnessResult]:
    return [
        r for r in classify_missingness(df, target_col, mnar_threshold=correlation_threshold)
        if r.mechanism == "MNAR"
    ]


class SmartMissingHandler:
    def __init__(
        self,
        target_col: str | None = None,
        skew_threshold: float = 1.0,
        correlation_threshold: float = 0.3,
        knn_neighbors: int = 5,
        high_cardinality_threshold: int = 50,
        mnar_correlation_threshold: float = 0.2,
        mnar_action: str = "impute",
        max_drop_pct: float = 5.0,
    ):
        self.target_col = target_col
        self.skew_threshold = skew_threshold
        self.correlation_threshold = correlation_threshold
        self.knn_neighbors = knn_neighbors
        self.high_cardinality_threshold = high_cardinality_threshold
        self.mnar_correlation_threshold = mnar_correlation_threshold
        self.mnar_action = mnar_action
        self.max_drop_pct = max_drop_pct

        self.imputers_: dict = {}
        self.imputation_log_: list = []
        self.mnar_results_: list[MissingnessResult] = []
        self.mnar_cols_: set[str] = set()

    def _get_numeric_strategy(self, df: pd.DataFrame, col: str) -> tuple[str, str]:
        series = df[col].dropna()
        skew = series.skew()

        diff = series.diff().dropna()
        if len(diff) > 10 and (
            (diff > 0).sum() / len(diff) > 0.7 or (diff < 0).sum() / len(diff) > 0.7
        ):
            return "ffill", "detected time-series trend"

        if abs(skew) > self.skew_threshold:
            return "median", f"skewed (skew={skew:.2f})"

        numeric_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c != col and c != self.target_col
        ]
        if numeric_cols:
            max_corr = df[numeric_cols + [col]].corr()[col].drop(col).abs().max()
            if max_corr > self.correlation_threshold and len(numeric_cols) >= 3:
                return "knn", f"correlated with other features (max r={max_corr:.2f})"

        return "mean", "default (approximately normal)"

    def _get_categorical_strategy(self, df: pd.DataFrame, col: str) -> tuple[str, str]:
        n = df[col].nunique()
        if n <= self.high_cardinality_threshold:
            return "most_frequent", f"cardinality={n}"
        return "missing_category", f"high cardinality ({n} unique)"

    def fit(self, df: pd.DataFrame) -> "SmartMissingHandler":
        self.mnar_results_ = classify_missingness(
            df, self.target_col, mnar_threshold=self.mnar_correlation_threshold
        )
        self.mnar_cols_ = {r.column for r in self.mnar_results_ if r.mechanism == "MNAR"}

        if self.target_col and self.target_col in df.columns:
            n_missing = df[self.target_col].isna().sum()
            pct = 100 * n_missing / len(df)
            if pct > self.max_drop_pct:
                warnings.warn(
                    f"Target '{self.target_col}' has {n_missing} missing rows "
                    f"({pct:.1f}%) — these will be dropped.",
                    UserWarning, stacklevel=2,
                )

        for col in df.columns:
            if col == self.target_col:
                continue
            if df[col].isna().sum() == 0:
                continue

            if col in self.mnar_cols_ and self.mnar_action == "flag":
                self.imputers_[col] = {"type": "flag"}
                self.imputation_log_.append({
                    "column": col, "strategy": "flag",
                    "reason": "suspected MNAR — adding missingness indicator",
                    "mnar": True,
                })
                continue

            if pd.api.types.is_numeric_dtype(df[col]):
                strategy, reason = self._get_numeric_strategy(df, col)
                if strategy == "knn":
                    num_cols = [
                        c for c in df.select_dtypes(include=[np.number]).columns
                        if c != self.target_col
                    ]
                    imp = KNNImputer(n_neighbors=self.knn_neighbors)
                    imp.fit(df[num_cols])
                    self.imputers_[col] = {"type": "knn", "imputer": imp, "columns": num_cols}
                elif strategy in ("mean", "median"):
                    imp = SimpleImputer(strategy=strategy)
                    imp.fit(df[[col]])
                    self.imputers_[col] = {"type": strategy, "imputer": imp}
                else:
                    self.imputers_[col] = {"type": "ffill"}
            else:
                strategy, reason = self._get_categorical_strategy(df, col)
                if strategy == "most_frequent":
                    imp = SimpleImputer(strategy="most_frequent")
                    imp.fit(df[[col]])
                    self.imputers_[col] = {"type": "most_frequent", "imputer": imp}
                else:
                    self.imputers_[col] = {"type": "missing_category", "fill_value": "Missing"}

            self.imputation_log_.append({
                "column": col,
                "missing_count": int(df[col].isna().sum()),
                "missing_pct": f"{100 * df[col].isna().mean():.1f}%",
                "strategy": strategy,
                "reason": reason,
                "mnar": col in self.mnar_cols_,
            })

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if self.target_col and self.target_col in df.columns:
            before = len(df)
            df = df.dropna(subset=[self.target_col])
            dropped = before - len(df)
            if dropped:
                pct = 100 * dropped / before
                if pct > self.max_drop_pct:
                    warnings.warn(
                        f"Dropped {dropped} rows ({pct:.1f}%) with missing target.",
                        UserWarning, stacklevel=2,
                    )

        for col, info in self.imputers_.items():
            if col not in df.columns:
                continue
            t = info["type"]
            try:
                if t == "flag":
                    df[f"{col}_missing"] = df[col].isna().astype(int)
                    df = df.drop(columns=[col])
                elif t == "knn":
                    cols = [c for c in info["columns"] if c in df.columns]
                    if col in cols:
                        imputed = info["imputer"].transform(df[cols])
                        df[col] = imputed[:, cols.index(col)]
                    else:
                        df[col] = df[col].fillna(df[col].median())
                elif t == "ffill":
                    df[col] = df[col].ffill().bfill()
                    if df[col].isna().any():
                        df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else 0)
                elif t == "missing_category":
                    df[col] = df[col].fillna(info["fill_value"])
                else:
                    df[col] = info["imputer"].transform(df[[col]])[:, 0]
            except Exception as e:
                warnings.warn(f"Imputation failed for '{col}' ({t}): {e}. Using fallback.")
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else 0)
                else:
                    df[col] = df[col].fillna(
                        df[col].mode().iloc[0] if df[col].notna().any() else "Unknown"
                    )

        for col in df.columns:
            if col == self.target_col or not df[col].isna().any():
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else 0)
            else:
                df[col] = df[col].fillna(
                    df[col].mode().iloc[0] if df[col].notna().any() else "Unknown"
                )

        return df

    def fit_transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        self.fit(df)
        return self.transform(df), self.get_report()

    def get_report(self) -> dict:
        return {
            "columns_imputed": len(self.imputation_log_),
            "missingness_classification": [
                {"column": r.column, "mechanism": r.mechanism,
                 "missing_pct": r.missing_pct, "note": r.note}
                for r in self.mnar_results_
            ],
            "mnar_suspected": [r.column for r in self.mnar_results_ if r.mechanism == "MNAR"],
            "imputation_details": self.imputation_log_,
        }


class AdvancedOutlierHandler:
    def __init__(
        self,
        method: str = "auto",
        action: str = "flag",
        iqr_multiplier: float = 1.5,
        zscore_threshold: float = 3.0,
        isolation_contamination: float = 0.05,
        max_removal_pct: float = 5.0,
        target_col: str | None = None,
    ):
        self.method = method
        self.action = action
        self.iqr_multiplier = iqr_multiplier
        self.zscore_threshold = zscore_threshold
        self.isolation_contamination = isolation_contamination
        self.max_removal_pct = max_removal_pct
        self.target_col = target_col

        self.outlier_info_: dict = {}
        self.outlier_log_: list = []
        self.isolation_forest_ = None

    def _iqr(self, series: pd.Series) -> tuple:
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - self.iqr_multiplier * iqr, q3 + self.iqr_multiplier * iqr
        return (series < lo) | (series > hi), lo, hi

    def _zscore(self, series: pd.Series) -> tuple:
        z = np.abs(stats.zscore(series, nan_policy="omit"))
        m, s = series.mean(), series.std()
        return z > self.zscore_threshold, m - self.zscore_threshold * s, m + self.zscore_threshold * s

    def _auto_method(self, series: pd.Series) -> tuple[str, str]:
        try:
            sample = series.dropna().sample(min(len(series), 1000), random_state=0)
            _, p = stats.shapiro(sample)
            if p > 0.05:
                return "zscore", "normally distributed"
        except Exception:
            pass
        return "iqr", "skewed — IQR more robust"

    def fit(self, df: pd.DataFrame) -> "AdvancedOutlierHandler":
        num_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c != self.target_col
        ]

        if self.method == "isolation_forest":
            from sklearn.ensemble import IsolationForest
            self.isolation_forest_ = IsolationForest(
                contamination=self.isolation_contamination, random_state=0,
            )
            self.isolation_forest_.fit(df[num_cols].fillna(df[num_cols].median()))
            return self

        for col in num_cols:
            series = df[col].dropna()
            if len(series) < 10:
                continue
            method = self.method
            reason = "user-specified"
            if method == "auto":
                method, reason = self._auto_method(series)

            outliers, lo, hi = self._iqr(df[col]) if method == "iqr" else self._zscore(df[col])
            n = int(outliers.sum())
            if n == 0:
                continue

            pct = 100 * n / len(df)
            if pct > self.max_removal_pct:
                warnings.warn(
                    f"Column '{col}': {pct:.1f}% of rows flagged as outliers "
                    f"(>{self.max_removal_pct}%).",
                    UserWarning, stacklevel=2,
                )

            self.outlier_info_[col] = {"method": method, "lo": lo, "hi": hi, "n": n, "pct": pct}
            self.outlier_log_.append({"column": col, "method": method, "n": n,
                                       "pct": f"{pct:.2f}%", "action": self.action, "reason": reason})
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        if self.method == "isolation_forest" and self.isolation_forest_:
            num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.target_col]
            pred = self.isolation_forest_.predict(df[num_cols].fillna(df[num_cols].median()))
            mask = pred == -1
            if self.action == "remove":
                pct = 100 * mask.sum() / len(df)
                if pct > self.max_removal_pct:
                    warnings.warn(f"Isolation Forest would remove {pct:.1f}% — flagging instead.")
                    self.action = "flag"
            if self.action == "flag":
                df["is_outlier"] = mask.astype(int)
            elif self.action == "remove":
                df = df[~mask]
            return df

        for col, info in self.outlier_info_.items():
            if col not in df.columns:
                continue
            lo, hi = info["lo"], info["hi"]
            if self.action == "cap":
                df[col] = df[col].clip(lo, hi)
            elif self.action == "flag":
                df[f"{col}_is_outlier"] = ((df[col] < lo) | (df[col] > hi)).astype(int)
            elif self.action == "remove":
                mask = (df[col] < lo) | (df[col] > hi)
                pct = 100 * mask.sum() / len(df)
                if pct > self.max_removal_pct:
                    warnings.warn(f"'{col}': {pct:.1f}% would be removed — capping instead.")
                    df[col] = df[col].clip(lo, hi)
                else:
                    df = df[~mask]
        return df

    def fit_transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        self.fit(df)
        return self.transform(df), self.get_report()

    def get_report(self) -> dict:
        return {
            "method": self.method, "action": self.action,
            "columns_processed": len(self.outlier_info_),
            "total_outliers": sum(i["n"] for i in self.outlier_info_.values()),
            "details": self.outlier_log_,
        }


class DataTypeCorrector:
    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold
        self.numeric_cols: list[str] = []
        self.datetime_cols: list[str] = []
        self.conversion_failures_: dict[str, list] = {}

    def fit(self, df: pd.DataFrame) -> "DataTypeCorrector":
        for col in df.columns:
            if df[col].dtype != object:
                continue
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().mean() > self.threshold:
                self.numeric_cols.append(col)
                failed = df[col][converted.isna() & df[col].notna()].unique()[:5].tolist()
                if failed:
                    self.conversion_failures_[col] = failed
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    dt = pd.to_datetime(df[col], errors="coerce")
                if dt.notna().mean() > self.threshold:
                    self.datetime_cols.append(col)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in self.datetime_cols:
            if col in df.columns:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def get_report(self) -> dict:
        return {
            "numeric_cols_converted": self.numeric_cols,
            "datetime_cols_converted": self.datetime_cols,
            "conversion_failures": self.conversion_failures_,
        }


def categorical_summary(
    df: pd.DataFrame,
    rare_threshold: float = 0.05,
) -> pd.DataFrame:
    """Summarize categorical columns with value counts, percentages, and rare flags.

    Args:
        df: DataFrame containing only the categorical columns to analyze.
        rare_threshold: Categories representing less than this fraction of
            total rows are flagged as rare (default 5%).

    Returns:
        Tidy DataFrame with columns ``column``, ``value``, ``count``,
        ``pct``, and ``rare``, sorted by column then descending count.
    """
    rows: list[dict] = []
    n = len(df)
    for col in df.columns:
        counts = df[col].value_counts(dropna=False)
        for val, cnt in counts.items():
            frac = cnt / n
            rows.append({
                "column": col,
                "value": val,
                "count": int(cnt),
                "pct": round(100 * frac, 1),
                "rare": frac < rare_threshold,
            })
    return pd.DataFrame(rows)


class FeatureFilter:
    def __init__(self, variance_thresh: float = 0.0):
        self.variance_thresh = variance_thresh
        self.drop_cols: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeatureFilter":
        self.drop_cols = [c for c in df.columns if df[c].nunique() <= 1]
        if self.variance_thresh > 0:
            num_cols = [
                c for c in df.select_dtypes(include=["int64", "float64"]).columns
                if c not in self.drop_cols
            ]
            if num_cols:
                try:
                    sel = VarianceThreshold(threshold=self.variance_thresh)
                    sel.fit(df[num_cols])
                    low_var = [c for c, keep in zip(num_cols, sel.get_support()) if not keep]
                    self.drop_cols.extend(low_var)
                except Exception:
                    pass
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=[c for c in self.drop_cols if c in df.columns], errors="ignore")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
