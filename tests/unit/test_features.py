import numpy as np
import pandas as pd
import pytest

from credit_risk.features.build import (
    add_engineered_features,
    add_sensitive_attributes,
    build_preprocessor,
    derive_age_group,
    derive_sex,
    encode_target,
    model_feature_columns,
    prepare_features,
)

pytestmark = pytest.mark.unit


def test_derive_sex():
    s = pd.Series(["male single", "female div/dep/mar", "male mar/wid", "weird"])
    assert derive_sex(s).tolist() == ["male", "female", "male", "unknown"]


@pytest.mark.parametrize("age,group", [(19, "<25"), (24, "<25"), (25, ">=25"), (75, ">=25")])
def test_age_group_boundaries(age, group):
    assert derive_age_group(pd.Series([age])).iloc[0] == group


def test_engineered_features_values():
    df = pd.DataFrame({"credit_amount": [1200, 3000], "duration": [12, 0], "age": [30, 0]})
    out = add_engineered_features(df)
    assert out.loc[0, "monthly_payment"] == pytest.approx(100.0)
    assert out.loc[0, "credit_to_age"] == pytest.approx(40.0)
    assert out.loc[0, "log_credit_amount"] == pytest.approx(np.log1p(1200))
    # division by zero is handled, no inf / NaN
    assert np.isfinite(out[["monthly_payment", "credit_to_age"]].to_numpy()).all()


def test_engineering_does_not_mutate_input(raw_df):
    before = raw_df.copy()
    add_engineered_features(raw_df)
    add_sensitive_attributes(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_protected_attributes_excluded_from_model(config):
    numeric, categorical = model_feature_columns(config)
    cols = set(numeric + categorical)
    for protected in ["personal_status", "foreign_worker", "sex", "age_group"]:
        assert protected not in cols


def test_target_not_in_features(raw_df, config):
    X = prepare_features(raw_df, config)
    assert config["data"]["target"] not in X.columns


def test_preprocessor_output_is_finite(raw_df, config):
    X = prepare_features(raw_df, config)
    Xt = build_preprocessor(config).fit_transform(X)
    assert Xt.shape[0] == len(raw_df)
    assert np.isfinite(Xt).all()


def test_preprocessor_handles_unseen_category(raw_df, config):
    X = prepare_features(raw_df, config)
    pre = build_preprocessor(config).fit(X)
    X_new = X.head(1).copy()
    X_new["purpose"] = "spaceship"
    assert np.isfinite(pre.transform(X_new)).all()


def test_encode_target():
    assert encode_target(pd.Series(["bad", "good", "bad"])).tolist() == [1, 0, 1]
