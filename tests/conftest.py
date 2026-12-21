import pytest

from insurance_cost.data import clean, load_data, train_test


@pytest.fixture(scope="session")
def df():
    return clean(load_data())


@pytest.fixture(scope="session")
def split(df):
    return train_test(df)
