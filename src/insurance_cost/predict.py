"""Load the saved model and predict for new people (Python API + CLI)."""
from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from . import config


def load_model(path=config.MODEL_PATH):
    return joblib.load(path)


def predict_charges(age: int, sex: str, bmi: float, children: int, smoker: str, region: str,
                    model=None) -> float:
    """Predicted annual insurance charges (USD) for one person."""
    model = model or load_model()
    row = pd.DataFrame([{"Age": age, "Sex": sex, "BMI": bmi, "Children": children,
                         "Smoker": smoker, "Region": region}])
    return float(max(model.predict(row)[0], 0.0))


def predict_with_interval(age: int, sex: str, bmi: float, children: int, smoker: str, region: str,
                          model=None) -> tuple[float, float, float]:
    """Return (point, lower, upper): a 90 % prediction interval from training out-of-fold residuals."""
    point = predict_charges(age, sex, bmi, children, smoker, region, model=model)
    q = json.loads(config.INTERVALS_PATH.read_text())["quantiles"][smoker]
    return point, max(point + q[0], 0.0), point + q[1]


def main():
    p = argparse.ArgumentParser(description="Predict medical insurance charges.")
    p.add_argument("--age", type=int, required=True)
    p.add_argument("--sex", choices=["male", "female"], required=True)
    p.add_argument("--bmi", type=float, required=True)
    p.add_argument("--children", type=int, default=0)
    p.add_argument("--smoker", choices=["yes", "no"], required=True)
    p.add_argument("--region", choices=["northeast", "northwest", "southeast", "southwest"],
                   required=True)
    a = p.parse_args()
    point, lo, hi = predict_with_interval(a.age, a.sex, a.bmi, a.children, a.smoker, a.region)
    print(f"Predicted charges: {point:,.0f} USD   (90% prediction interval: {lo:,.0f} - {hi:,.0f})")


if __name__ == "__main__":
    main()
