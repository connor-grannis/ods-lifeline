"""SHAP-based global and local interpretability artifacts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def global_shap(model, X: pd.DataFrame, max_display: int = 20) -> pd.DataFrame:
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    return pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    ).head(max_display)


def local_shap(model, X: pd.DataFrame, idx: int) -> dict[str, float]:
    explainer = shap.Explainer(model, X)
    sv = explainer(X.iloc[[idx]])
    return dict(zip(X.columns, sv.values[0]))
