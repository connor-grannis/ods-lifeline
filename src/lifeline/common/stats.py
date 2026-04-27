"""Descriptive and inferential statistics for EDA and cohort analysis.

Public API
----------
Stats(df)
    .normality(column, alpha)           -> NormalityResult
    .anova(categorical, numerical, ...) -> AnovaResult
    .chi2_matrix(columns)               -> pd.DataFrame  (p-values, NaN = invalid)
    .correlation_matrix(columns, ...)   -> pd.DataFrame
    .find_outliers(column, ...)         -> pd.DataFrame
    .log_rank(time_col, event_col, ...) -> LogRankResult
    .kruskal_wallis(categorical, numerical, ...) -> AnovaResult
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd


@dataclass
class NormalityResult:
    column: str
    test: str
    statistic: float
    p_value: float
    is_normal: bool


@dataclass
class AnovaResult:
    result: pd.DataFrame
    p_value: float
    reject_h0: bool
    pairwise: pd.DataFrame | None = None


@dataclass
class LogRankResult:
    group_col: str
    groups: list
    test_statistic: float
    p_value: float
    reject_h0: bool
    group_summary: pd.DataFrame


class Stats:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def normality(self, column: str, alpha: float = 0.05) -> NormalityResult:
        series = self.df[column].dropna()
        if len(series) <= 5000:
            stat, p = stats.shapiro(series)
            test = "shapiro"
        else:
            stat, p = stats.kstest(series, "norm", args=(series.mean(), series.std()))
            test = "kstest"
        return NormalityResult(column=column, test=test, statistic=float(stat),
                               p_value=float(p), is_normal=p > alpha)

    def anova(self, categorical: str, numerical: str, alpha: float = 0.05,
              pairwise: bool = True) -> AnovaResult:
        model = ols(f"{numerical} ~ C({categorical})", data=self.df).fit()
        result = sm.stats.anova_lm(model, typ=2)
        p = float(result.iat[0, 3])
        reject = p < alpha

        pairwise_result = None
        if pairwise and reject:
            tukey = pairwise_tukeyhsd(self.df[numerical], self.df[categorical], alpha=alpha)
            pairwise_result = pd.DataFrame(
                data=tukey.summary().data[1:], columns=tukey.summary().data[0]
            )

        return AnovaResult(result=result, p_value=p, reject_h0=reject, pairwise=pairwise_result)

    def chi2_matrix(self, columns: list[str]) -> pd.DataFrame:
        matrix = pd.DataFrame(np.nan, index=columns, columns=columns)
        for i, col_a in enumerate(columns):
            for j in range(i + 1, len(columns)):
                col_b = columns[j]
                ct = pd.crosstab(self.df[col_a], self.df[col_b])
                _, p, _, expected = stats.chi2_contingency(ct)
                valid = (expected >= 5).sum() / expected.size >= 0.20
                value = round(p, 10) if valid else np.nan
                matrix.at[col_a, col_b] = value
                matrix.at[col_b, col_a] = value
        return matrix

    def correlation_matrix(
        self,
        columns: list[str] | None = None,
        method: str = "pearson",
        alpha: float = 0.05,
        mask_insignificant: bool = True,
    ) -> pd.DataFrame:
        cols = columns or self.df.select_dtypes(include=[np.number]).columns.tolist()
        sub = self.df[cols].dropna()
        corr_fn = stats.pearsonr if method == "pearson" else stats.spearmanr

        n = len(cols)
        corr = pd.DataFrame(np.nan, index=cols, columns=cols)
        np.fill_diagonal(corr.values, 1.0)

        for i in range(n):
            for j in range(i + 1, n):
                r, p = corr_fn(sub[cols[i]], sub[cols[j]])
                value = round(float(r), 6) if (not mask_insignificant or p < alpha) else np.nan
                corr.iat[i, j] = value
                corr.iat[j, i] = value

        return corr

    def find_outliers(self, column: str, q_low: float = 0.25, q_high: float = 0.75,
                      multiplier: float = 1.5) -> pd.DataFrame:
        q1 = self.df[column].quantile(q_low)
        q3 = self.df[column].quantile(q_high)
        iqr = q3 - q1
        lo, hi = q1 - multiplier * iqr, q3 + multiplier * iqr
        mask = (self.df[column] < lo) | (self.df[column] > hi)
        return self.df.loc[mask].sort_values(column, ascending=False)

    def kruskal_wallis(self, categorical: str, numerical: str, alpha: float = 0.05,
                       pairwise: bool = True) -> AnovaResult:
        groups = [g[numerical].dropna().values
                  for _, g in self.df.groupby(categorical)]
        stat, p = stats.kruskal(*groups)
        reject = p < alpha

        pairwise_result = None
        if pairwise and reject:
            try:
                from scikit_posthocs import posthoc_dunn
                pairwise_result = posthoc_dunn(
                    self.df, val_col=numerical, group_col=categorical, p_adjust="bonferroni"
                )
            except ImportError:
                pass

        omnibus = pd.DataFrame(
            {"H-statistic": [stat], "p-value": [p]},
            index=[categorical],
        )
        return AnovaResult(result=omnibus, p_value=float(p), reject_h0=reject,
                           pairwise=pairwise_result)

    def log_rank(
        self,
        time_col: str,
        event_col: str,
        group_col: str,
        alpha: float = 0.05,
    ) -> LogRankResult:
        try:
            from lifelines.statistics import multivariate_logrank_test
        except ImportError as e:
            raise ImportError("pip install lifelines") from e

        sub = self.df[[time_col, event_col, group_col]].dropna()
        result = multivariate_logrank_test(
            sub[time_col], sub[group_col], sub[event_col]
        )

        groups = sorted(sub[group_col].unique().tolist())
        summary_rows = []
        for g in groups:
            g_df = sub[sub[group_col] == g]
            observed = g_df[event_col].sum()
            median_t = g_df[time_col].median()
            summary_rows.append({"group": g, "n": len(g_df),
                                  "n_events": int(observed), "median_time": median_t})

        return LogRankResult(
            group_col=group_col,
            groups=groups,
            test_statistic=float(result.test_statistic),
            p_value=float(result.p_value),
            reject_h0=result.p_value < alpha,
            group_summary=pd.DataFrame(summary_rows),
        )
