"""Feature engineering as a scikit-learn transformer (so it is fitted/applied inside the pipeline
and can never leak information from the test set)."""
from __future__ import annotations

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


class InsuranceFeatures(BaseEstimator, TransformerMixin):
    """Adds domain features:

    * ``Obese``        - BMI >= 30 (WHO obesity threshold)
    * ``Smoker Obese`` - smoker AND obese (the highest-cost group in the data)
    * ``Age Smoker``   - age x smoker interaction (optional, off by default)
    """

    def __init__(self, obesity_bmi: float = config.OBESITY_BMI, age_smoker: bool = False):
        self.obesity_bmi = obesity_bmi
        self.age_smoker = age_smoker

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        smoker = (X["Smoker"] == "yes").astype(int)
        X["Obese"] = (X["BMI"] >= self.obesity_bmi).astype(int)
        X["Smoker Obese"] = smoker * X["Obese"]
        if self.age_smoker:
            X["Age Smoker"] = X["Age"] * smoker
        return X

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_) + ["Obese", "Smoker Obese"]
        if self.age_smoker:
            names.append("Age Smoker")
        return names


def build_preprocessor(age_smoker: bool = False) -> ColumnTransformer:
    numeric = config.RAW_NUMERIC + (["Age Smoker"] if age_smoker else [])
    binary = ["Obese", "Smoker Obese"]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             config.RAW_CATEGORICAL),
            ("bin", "passthrough", binary),
        ],
        verbose_feature_names_out=True,
    )


def feature_pipeline(age_smoker: bool = False):
    """Engineer + preprocess, as one unit."""
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("engineer", InsuranceFeatures(age_smoker=age_smoker)),
        ("preprocess", build_preprocessor(age_smoker=age_smoker)),
    ])
