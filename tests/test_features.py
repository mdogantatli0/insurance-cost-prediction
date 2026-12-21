import pandas as pd

from insurance_cost.features import InsuranceFeatures, feature_pipeline


def _row(bmi, smoker):
    return pd.DataFrame([{"Age": 40, "Sex": "male", "BMI": bmi, "Children": 1,
                          "Smoker": smoker, "Region": "northeast"}])


def test_obese_threshold_is_inclusive():
    out = InsuranceFeatures().fit(_row(30, "no")).transform(_row(30, "no"))
    assert out["Obese"].iloc[0] == 1
    out = InsuranceFeatures().fit(_row(29.9, "no")).transform(_row(29.9, "no"))
    assert out["Obese"].iloc[0] == 0


def test_smoker_obese_interaction():
    f = InsuranceFeatures()
    X = pd.concat([_row(35, "yes"), _row(35, "no"), _row(25, "yes")], ignore_index=True)
    out = f.fit(X).transform(X)
    assert out["Smoker Obese"].tolist() == [1, 0, 0]


def test_transform_does_not_mutate_input():
    X = _row(35, "yes")
    before = X.copy()
    InsuranceFeatures().fit(X).transform(X)
    pd.testing.assert_frame_equal(X, before)


def test_feature_pipeline_output_shape(split):
    X_train, X_test, *_ = split
    fp = feature_pipeline().fit(X_train)
    Z = fp.transform(X_test)
    assert Z.shape == (len(X_test), 13)
    assert not pd.isna(Z).any()


def test_unseen_category_does_not_crash(split):
    X_train, *_ = split
    fp = feature_pipeline().fit(X_train)
    X_new = _row(28, "no")
    X_new["Region"] = "mars"
    assert fp.transform(X_new).shape[0] == 1
