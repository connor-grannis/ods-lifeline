"""Survival + horizon metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sksurv.metrics import concordance_index_censored, integrated_brier_score


def c_index(event: np.ndarray, time: np.ndarray, risk_score: np.ndarray) -> float:
    result = concordance_index_censored(event.astype(bool), time, risk_score)
    return float(result[0])


def brier_score(
    survival_train,
    survival_test,
    estimate: np.ndarray,
    times: np.ndarray,
) -> float:
    _, ibs = integrated_brier_score(survival_train, survival_test, estimate, times)
    return float(ibs)


def horizon_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "auroc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
    }
