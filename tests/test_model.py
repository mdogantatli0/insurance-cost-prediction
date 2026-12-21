import numpy as np
import pandas as pd
import pytest

from insurance_cost import config
from insurance_cost.evaluate import bootstrap_ci, regression_metrics, within_pct
from insurance_cost.intervals import ResidualIntervals
from insurance_cost.models import get_models, make_pipeline
from insurance_cost.predict import load_model, predict_charges


@pytest.fixture(scope="module")
def fitted(split):
    X_train, _, y_train, _ = split
    return make_pipeline(get_models()["Linear Regression"]).fit(X_train, y_train)


def test_pipeline_beats_baseline(split, fitted):
    X_train, X_test, y_train, y_test = split
    base = make_pipeline(get_models()["Baseline (mean)"]).fit(X_train, y_train)
    assert regression_metrics(y_test, fitted.predict(X_test))["R2"] > 0.85
    assert regression_metrics(y_test, base.predict(X_test))["R2"] < 0.05


def test_pipeline_accepts_raw_dataframe(fitted):
    row = pd.DataFrame([{"Age": 30, "Sex": "female", "BMI": 24.0, "Children": 0,
                         "Smoker": "no", "Region": "southwest"}])
    assert np.isfinite(fitted.predict(row)[0])


def test_smoking_increases_predicted_charges(fitted):
    base = {"Age": 40, "Sex": "male", "BMI": 27.0, "Children": 2, "Region": "northwest"}
    no = fitted.predict(pd.DataFrame([{**base, "Smoker": "no"}]))[0]
    yes = fitted.predict(pd.DataFrame([{**base, "Smoker": "yes"}]))[0]
    assert yes > no + 5000


def test_age_increases_predicted_charges(fitted):
    base = {"Sex": "male", "BMI": 27.0, "Children": 0, "Smoker": "no", "Region": "northwest"}
    young = fitted.predict(pd.DataFrame([{**base, "Age": 20}]))[0]
    old = fitted.predict(pd.DataFrame([{**base, "Age": 60}]))[0]
    assert old > young


def test_metrics_perfect_prediction():
    y = np.array([1000.0, 2000.0, 3000.0])
    m = regression_metrics(y, y)
    assert m["R2"] == 1 and m["MAE"] == 0 and m["RMSE"] == 0


def test_within_pct():
    r = within_pct([100, 100], [105, 150], thresholds=(10, 60))
    assert r == {"within_10%": 50.0, "within_60%": 100.0}


def test_bootstrap_ci_contains_point_estimate(split, fitted):
    _, X_test, _, y_test = split
    pred = fitted.predict(X_test)
    lo, hi = bootstrap_ci(y_test, pred, "R2", n_boot=300)
    assert lo < regression_metrics(y_test, pred)["R2"] < hi


def test_interval_coverage_is_close_to_nominal(split, fitted):
    X_train, X_test, y_train, y_test = split
    ri = ResidualIntervals(fitted, alpha=0.10).fit(X_train, y_train)
    lo, hi = ri.predict_interval(X_test, fitted.predict(X_test))
    cov = ResidualIntervals.coverage(y_test, lo, hi)
    assert 0.82 <= cov <= 0.97
    assert (lo >= 0).all() and (hi >= lo).all()


def test_saved_model_loads_and_predicts():
    assert config.MODEL_PATH.exists(), "run `python -m insurance_cost.train` first"
    model = load_model()
    value = predict_charges(35, "male", 33, 1, "yes", "southeast", model=model)
    assert 25_000 < value < 55_000


def test_interval_contains_point_and_is_ordered():
    from insurance_cost.predict import predict_with_interval
    point, lo, hi = predict_with_interval(45, "male", 30.0, 2, "no", "northeast")
    assert 0 <= lo < point < hi
