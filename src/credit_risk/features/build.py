"""Feature engineering and the sklearn preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Binary split at 25 follows the fairness literature on German Credit
# (e.g. Kamiran & Calders 2009) and keeps both groups large enough to measure.
AGE_BINS = [0, 24, 200]
AGE_LABELS = ["<25", ">=25"]


def derive_sex(personal_status: pd.Series) -> pd.Series:
    """Extract sex from the combined ``personal_status`` attribute."""
    return personal_status.astype(str).str.split(" ").str[0].map({"male": "male", "female": "female"}).fillna("unknown")


def derive_age_group(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS).astype(str)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain features. Pure function: does not mutate the input."""
    out = df.copy()
    duration = out["duration"].replace(0, np.nan)
    age = out["age"].replace(0, np.nan)
    out["monthly_payment"] = (out["credit_amount"] / duration).fillna(0.0)
    out["credit_to_age"] = (out["credit_amount"] / age).fillna(0.0)
    out["log_credit_amount"] = np.log1p(out["credit_amount"].clip(lower=0))
    return out


def add_sensitive_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Add audit-only columns (never fed to the model)."""
    out = df.copy()
    if "personal_status" in out:
        out["sex"] = derive_sex(out["personal_status"])
    if "age" in out:
        out["age_group"] = derive_age_group(out["age"])
    return out


def model_feature_columns(config: dict) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column lists used as model inputs."""
    f = config["features"]
    numeric = list(f["numeric"]) + list(f["engineered"])
    categorical = list(f["categorical"])
    excluded = set(f.get("excluded_from_model", []))
    return [c for c in numeric if c not in excluded], [c for c in categorical if c not in excluded]


def build_preprocessor(config: dict) -> ColumnTransformer:
    numeric, categorical = model_feature_columns(config)
    numeric_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def prepare_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Raw applicant rows -> model input frame (engineered, only model columns)."""
    numeric, categorical = model_feature_columns(config)
    enriched = add_engineered_features(df)
    return enriched[numeric + categorical]


def encode_target(y: pd.Series, positive_label: str = "bad") -> pd.Series:
    return (y.astype(str) == positive_label).astype(int)
