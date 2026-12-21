import pytest

from insurance_cost import config
from insurance_cost.data import clean, load_data, train_test, validate


def test_load_has_expected_columns():
    df = load_data()
    assert set(config.RAW_FEATURES + [config.TARGET]) <= set(df.columns)
    assert len(df) == 1338


def test_validate_passes_on_real_data():
    report = validate(load_data())
    assert report["missing_values"] == 0
    assert report["duplicates"] == 1


def test_validate_rejects_bad_category():
    df = load_data()
    df.loc[0, "Smoker"] = "maybe"
    with pytest.raises(ValueError):
        validate(df)


def test_validate_rejects_missing_column():
    with pytest.raises(ValueError):
        validate(load_data().drop(columns=["BMI"]))


def test_clean_removes_duplicates():
    assert len(clean(load_data())) == 1337


def test_split_is_stratified_and_disjoint(df):
    X_train, X_test, _, _ = train_test(df)
    assert len(X_train) + len(X_test) == len(df)
    assert set(X_train.index).isdisjoint(X_test.index)
    r_train = (X_train["Smoker"] == "yes").mean()
    r_test = (X_test["Smoker"] == "yes").mean()
    assert abs(r_train - r_test) < 0.01


def test_split_is_reproducible(df):
    a = train_test(df)[0].index
    b = train_test(df)[0].index
    assert list(a) == list(b)
