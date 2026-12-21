"""Model zoo and hyper-parameter search spaces."""
from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from . import config
from .features import feature_pipeline


def get_models() -> dict:
    """Default (untuned) models. Names are used throughout the reports."""
    rs = config.RANDOM_STATE
    return {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=1.0, max_iter=20000),
        "Elastic Net": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=20000),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=rs),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=rs),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20, random_state=rs),
    }


def make_pipeline(model, age_smoker: bool = False) -> Pipeline:
    return Pipeline([("features", feature_pipeline(age_smoker)), ("model", model)])


# Search spaces for RandomizedSearchCV (keys are prefixed with "model__")
def search_spaces() -> dict:
    rs = config.RANDOM_STATE
    return {
        "Ridge": (Ridge(), {"model__alpha": [0.01, 0.1, 1, 3, 10, 30, 100]}),
        "Elastic Net": (
            ElasticNet(max_iter=50000),
            {"model__alpha": [0.001, 0.01, 0.1, 1, 10], "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
        ),
        "Random Forest": (
            RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=rs),
            {"model__max_depth": [3, 4, 5, 6, 8, None],
             "model__min_samples_leaf": [3, 5, 10, 20],
             "model__max_features": [0.5, 0.75, 1.0]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingRegressor(random_state=rs),
            {"model__max_iter": [100, 200, 400],
             "model__learning_rate": [0.02, 0.05, 0.1],
             "model__max_depth": [2, 3, 4],
             "model__min_samples_leaf": [10, 20, 40],
             "model__l2_regularization": [0.0, 0.1, 1.0]},
        ),
    }
