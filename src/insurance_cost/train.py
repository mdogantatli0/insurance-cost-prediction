"""Reproducible training entry point:  ``python -m insurance_cost.train``

Loads and validates the data, tunes the candidate models with cross-validation on the training
set only, evaluates once on the held-out test set, and saves the model + metrics.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold, RandomizedSearchCV, RepeatedKFold, cross_validate

from . import config
from .data import clean, load_data, train_test, validate
from .evaluate import bootstrap_ci, regression_metrics, within_pct
from .intervals import ResidualIntervals
from .models import get_models, make_pipeline, search_spaces


def run(verbose: bool = True) -> dict:
    df = load_data()
    report = validate(df)
    df = clean(df)
    X_train, X_test, y_train, y_test = train_test(df)

    rcv = RepeatedKFold(n_splits=config.CV_FOLDS, n_repeats=3, random_state=config.RANDOM_STATE)
    cv = KFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    results = {}
    fitted = {}
    spaces = search_spaces()
    for name, model in get_models().items():
        pipe = make_pipeline(model)
        cvres = cross_validate(pipe, X_train, y_train, cv=rcv,
                               scoring=("r2", "neg_mean_absolute_error"), n_jobs=1)
        entry = {
            "cv_r2_mean": float(cvres["test_r2"].mean()),
            "cv_r2_std": float(cvres["test_r2"].std()),
            "cv_mae_mean": float(-cvres["test_neg_mean_absolute_error"].mean()),
        }
        pipe.fit(X_train, y_train)
        entry["test"] = regression_metrics(y_test, pipe.predict(X_test))
        fitted[name] = pipe

        if name in spaces:
            base, grid = spaces[name]
            search = RandomizedSearchCV(
                make_pipeline(base), grid, n_iter=min(25, int(np.prod([len(v) for v in grid.values()]))),
                cv=cv, scoring="neg_mean_absolute_error", random_state=config.RANDOM_STATE, n_jobs=-1)
            search.fit(X_train, y_train)
            entry["tuned_params"] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            entry["tuned_cv_mae"] = float(-search.best_score_)
            entry["tuned_test"] = regression_metrics(y_test, search.best_estimator_.predict(X_test))
            fitted[name + " (tuned)"] = search.best_estimator_
        results[name] = entry
        if verbose:
            print(f"{name:20s} CV R2 {entry['cv_r2_mean']:.4f}  test R2 {entry['test']['R2']:.4f}")

    # Model selection uses CROSS-VALIDATION only (never the test set).
    # One-standard-error rule: among all models whose CV R2 is within one standard error of the
    # best, pick the simplest one (ordered by complexity below).
    complexity = ["Linear Regression", "Ridge", "Lasso", "Elastic Net", "Decision Tree",
                  "Gradient Boosting", "Random Forest"]
    candidates = {k: results[k] for k in complexity}
    top = max(candidates.values(), key=lambda v: v["cv_r2_mean"])
    n_folds = config.CV_FOLDS * 3
    threshold = top["cv_r2_mean"] - top["cv_r2_std"] / np.sqrt(n_folds)
    best_name = next(k for k in complexity if candidates[k]["cv_r2_mean"] >= threshold)
    final = clone(make_pipeline(get_models()[best_name]))
    final.fit(X_train, y_train)
    y_pred = final.predict(X_test)
    test_metrics = regression_metrics(y_test, y_pred)
    ci = {m: bootstrap_ci(y_test, y_pred, m, n_boot=2000) for m in ("R2", "MAE")}

    ri = ResidualIntervals(final, alpha=0.10).fit(X_train, y_train)
    lo, hi = ri.predict_interval(X_test, y_pred)

    summary = {
        "data_validation": report,
        "n_train": len(X_train), "n_test": len(X_test),
        "selected_model": best_name,
        "selection_rule": "simplest model within 1 SE of the best mean R2 (3x repeated 5-fold CV, training set only)",
        "test_metrics": test_metrics,
        "test_ci_95": {k: list(v) for k, v in ci.items()},
        "within_pct": within_pct(y_test, y_pred),
        "interval_90_coverage": ResidualIntervals.coverage(y_test, lo, hi),
        "models": results,
    }
    joblib.dump(final, config.MODEL_PATH)
    config.INTERVALS_PATH.write_text(json.dumps(
        {"alpha": ri.alpha, "group_col": ri.group_col, "quantiles": {k: list(map(float, v)) for k, v in ri.q_.items()}},
        indent=2))
    config.METRICS_PATH.write_text(json.dumps(summary, indent=2, default=float))
    if verbose:
        print(f"\nSelected: {best_name}  test R2 {test_metrics['R2']:.4f}  MAE {test_metrics['MAE']:,.0f}")
    return summary


if __name__ == "__main__":
    run()
