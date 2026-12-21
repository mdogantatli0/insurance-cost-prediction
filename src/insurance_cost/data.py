"""Data loading, validation and splitting."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

VALID_SEX = {"male", "female"}
VALID_SMOKER = {"yes", "no"}
VALID_REGION = {"northeast", "northwest", "southeast", "southwest"}


def load_data(path=config.DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and rename columns to readable names."""
    df = pd.read_csv(path).rename(columns=config.COLUMN_RENAME)
    return df


def validate(df: pd.DataFrame) -> dict:
    """Run data-quality checks and return a report. Raises ValueError on hard failures."""
    expected = set(config.RAW_FEATURES + [config.TARGET])
    missing_cols = expected - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {sorted(missing_cols)}")

    report = {
        "rows": len(df),
        "missing_values": int(df[list(expected)].isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "invalid_sex": int((~df["Sex"].isin(VALID_SEX)).sum()),
        "invalid_smoker": int((~df["Smoker"].isin(VALID_SMOKER)).sum()),
        "invalid_region": int((~df["Region"].isin(VALID_REGION)).sum()),
        "age_out_of_range": int((~df["Age"].between(18, 100)).sum()),
        "bmi_out_of_range": int((~df["BMI"].between(10, 70)).sum()),
        "negative_children": int((df["Children"] < 0).sum()),
        "non_positive_charges": int((df[config.TARGET] <= 0).sum()),
    }
    hard = [k for k in ("invalid_sex", "invalid_smoker", "invalid_region", "negative_children",
                        "non_positive_charges", "missing_values") if report[k] > 0]
    if hard:
        raise ValueError(f"Data validation failed: {hard} -> {report}")
    return report


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows and reset the index."""
    return df.drop_duplicates().reset_index(drop=True)


def split_xy(df: pd.DataFrame):
    X = df[config.RAW_FEATURES].copy()
    y = df[config.TARGET].copy()
    return X, y


def train_test(df: pd.DataFrame):
    """Stratified (by smoking status) train/test split. Returns X_train, X_test, y_train, y_test."""
    X, y = split_xy(df)
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=X["Smoker"]
    )
