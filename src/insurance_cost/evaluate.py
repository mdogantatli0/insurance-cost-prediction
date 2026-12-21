"""Metrics, bootstrap confidence intervals and segment error analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from . import config


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MedAE": median_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAPE (%)": mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


def bootstrap_ci(y_true, y_pred, metric="R2", n_boot=2000, alpha=0.05, seed=config.RANDOM_STATE):
    """Percentile bootstrap confidence interval of a test-set metric."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(regression_metrics(y_true[idx], y_pred[idx])[metric])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def error_by_segment(X: pd.DataFrame, y_true, y_pred, by: str, bins=None) -> pd.DataFrame:
    """MAE / MAPE / bias per segment of a feature (categorical or binned numeric)."""
    d = X.copy()
    d["y"] = np.asarray(y_true)
    d["pred"] = np.asarray(y_pred)
    d["err"] = d["pred"] - d["y"]
    d["abs_err"] = d["err"].abs()
    d["ape"] = d["abs_err"] / d["y"] * 100
    key = pd.cut(d[by], bins=bins) if bins is not None else d[by]
    out = d.groupby(key, observed=True).agg(
        n=("y", "size"),
        MAE=("abs_err", "mean"),
        MAPE=("ape", "mean"),
        Bias=("err", "mean"),
    )
    out.index.name = by
    return out.round(1)


def within_pct(y_true, y_pred, thresholds=(10, 20, 30)) -> dict:
    ape = np.abs(np.asarray(y_pred) - np.asarray(y_true)) / np.asarray(y_true) * 100
    return {f"within_{t}%": float((ape <= t).mean() * 100) for t in thresholds}
