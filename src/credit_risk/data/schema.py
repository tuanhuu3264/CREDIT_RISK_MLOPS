"""Data quality contract (Pandera).

Used in three places:
1. training pipeline - validate raw data before fitting,
2. tests/data       - data quality tests,
3. CI               - fails the build if a new data drop breaks the contract.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

from credit_risk.data.ingest import CATEGORIES, NUMERIC_RANGES


def _numeric_column(lo: int, hi: int) -> Column:
    return Column(int, checks=Check.in_range(lo, hi), nullable=False, coerce=True)


def build_raw_schema(target: str = "class") -> DataFrameSchema:
    columns: dict[str, Column] = {
        col: Column(str, checks=Check.isin(levels), nullable=False) for col, levels in CATEGORIES.items()
    }
    columns.update({col: _numeric_column(lo, hi) for col, (lo, hi) in NUMERIC_RANGES.items()})
    columns[target] = Column(str, checks=Check.isin(["good", "bad"]), nullable=False)

    return DataFrameSchema(
        columns,
        strict=False,  # allow extra columns, but required ones must exist
        checks=[
            # Dataset-level checks
            Check(lambda df: len(df) >= 100, error="dataset has fewer than 100 rows"),
            Check(
                lambda df: df[target].eq("bad").mean() >= 0.05,
                error="positive class (bad) below 5% - check labelling",
            ),
        ],
    )


def validate_raw(df: pd.DataFrame, target: str = "class") -> pd.DataFrame:
    """Validate and return a type-coerced copy; raises ``SchemaErrors`` on failure."""
    return build_raw_schema(target).validate(df, lazy=True)


__all__ = ["build_raw_schema", "validate_raw", "pa"]
