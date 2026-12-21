"""Prediction intervals from out-of-fold residual quantiles (distribution-free, per smoker group).

Point predictions alone hide how uncertain an individual quote is. Here we use residuals from
cross-validation on the *training* set only, so the test set stays untouched for an honest
coverage check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

from . import config


class ResidualIntervals:
    def __init__(self, pipeline, alpha: float = 0.10, group_col: str = "Smoker"):
        self.pipeline = pipeline
        self.alpha = alpha
        self.group_col = group_col

    def fit(self, X: pd.DataFrame, y):
        cv = KFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
        oof = cross_val_predict(clone(self.pipeline), X, y, cv=cv)
        resid = np.asarray(y) - oof
        self.q_ = {}
        for g in X[self.group_col].unique():
            r = resid[(X[self.group_col] == g).to_numpy()]
            self.q_[g] = (np.quantile(r, self.alpha / 2), np.quantile(r, 1 - self.alpha / 2))
        return self

    def predict_interval(self, X: pd.DataFrame, point_pred):
        point_pred = np.asarray(point_pred)
        lo = np.empty_like(point_pred, dtype=float)
        hi = np.empty_like(point_pred, dtype=float)
        for g, (ql, qh) in self.q_.items():
            m = (X[self.group_col] == g).to_numpy()
            lo[m] = point_pred[m] + ql
            hi[m] = point_pred[m] + qh
        return np.maximum(lo, 0), hi

    @staticmethod
    def coverage(y_true, lo, hi) -> float:
        y_true = np.asarray(y_true)
        return float(((y_true >= lo) & (y_true <= hi)).mean())
