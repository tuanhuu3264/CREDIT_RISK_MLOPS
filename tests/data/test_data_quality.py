"""Data quality tests - the data contract from credit_risk.data.schema."""

import pandas as pd
import pandera.errors as pe
import pytest

from credit_risk.config import resolve_path
from credit_risk.data.ingest import CATEGORIES, NUMERIC_RANGES
from credit_risk.data.schema import validate_raw

pytestmark = pytest.mark.data


def test_valid_data_passes(raw_df):
    validated = validate_raw(raw_df)
    assert len(validated) == len(raw_df)


def test_all_expected_columns_present(raw_df):
    expected = set(CATEGORIES) | set(NUMERIC_RANGES) | {"class"}
    assert expected <= set(raw_df.columns)


@pytest.mark.parametrize("column", ["age", "checking_status", "class"])
def test_missing_column_fails(raw_df, column):
    with pytest.raises(pe.SchemaErrors):
        validate_raw(raw_df.drop(columns=[column]))


@pytest.mark.parametrize("column,bad_value", [("age", 5), ("duration", 0), ("credit_amount", -100)])
def test_out_of_range_numeric_fails(raw_df, column, bad_value):
    df = raw_df.copy()
    df.loc[0, column] = bad_value
    with pytest.raises(pe.SchemaErrors):
        validate_raw(df)


def test_unknown_category_fails(raw_df):
    df = raw_df.copy()
    df.loc[0, "purpose"] = "crypto"
    with pytest.raises(pe.SchemaErrors):
        validate_raw(df)


def test_null_values_fail(raw_df):
    df = raw_df.copy()
    df["housing"] = df["housing"].astype(object)
    df.loc[3, "housing"] = None
    with pytest.raises(pe.SchemaErrors):
        validate_raw(df)


def test_invalid_label_fails(raw_df):
    df = raw_df.copy()
    df.loc[0, "class"] = "maybe"
    with pytest.raises(pe.SchemaErrors):
        validate_raw(df)


def test_too_few_rows_fails(raw_df):
    with pytest.raises(pe.SchemaErrors):
        validate_raw(raw_df.head(20))


def test_positive_class_not_too_rare(raw_df):
    rate = raw_df["class"].eq("bad").mean()
    assert 0.05 <= rate <= 0.7


def test_duplicate_rate_is_low(raw_df):
    assert raw_df.duplicated().mean() < 0.01


def test_real_dataset_matches_contract():
    """Runs only if the real data has been downloaded (make data / CI)."""
    path = resolve_path("data/raw/german_credit.csv")
    if not path.exists():
        pytest.skip("real dataset not downloaded")
    df = pd.read_csv(path)
    validate_raw(df)
    assert len(df) == 1000
    assert df["class"].eq("bad").mean() == pytest.approx(0.30, abs=0.01)
