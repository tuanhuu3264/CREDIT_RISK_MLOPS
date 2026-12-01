"""Data ingestion: OpenML download, local CSV, or synthetic data.

The German Credit (Statlog) dataset is available on OpenML as ``credit-g``
(id 31). The synthetic generator produces data with the *same schema* so that
unit tests and CI can run offline and fast.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from credit_risk.config import load_config, resolve_path

logger = logging.getLogger(__name__)

# Categorical levels exactly as they appear in OpenML credit-g.
CATEGORIES: dict[str, list[str]] = {
    "checking_status": ["<0", "0<=X<200", ">=200", "no checking"],
    "credit_history": [
        "no credits/all paid",
        "all paid",
        "existing paid",
        "delayed previously",
        "critical/other existing credit",
    ],
    "purpose": [
        "new car",
        "used car",
        "furniture/equipment",
        "radio/tv",
        "domestic appliance",
        "repairs",
        "education",
        "vacation",
        "retraining",
        "business",
        "other",
    ],
    "savings_status": ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"],
    "employment": ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
    "personal_status": [
        "male div/sep",
        "female div/dep/mar",
        "male single",
        "male mar/wid",
        "female single",
    ],
    "other_parties": ["none", "co applicant", "guarantor"],
    "property_magnitude": ["real estate", "life insurance", "car", "no known property"],
    "other_payment_plans": ["bank", "stores", "none"],
    "housing": ["rent", "own", "for free"],
    "job": [
        "unemp/unskilled non res",
        "unskilled resident",
        "skilled",
        "high qualif/self emp/mgmt",
    ],
    "own_telephone": ["none", "yes"],
    "foreign_worker": ["yes", "no"],
}

NUMERIC_RANGES: dict[str, tuple[int, int]] = {
    "duration": (4, 72),
    "credit_amount": (250, 18424),
    "installment_commitment": (1, 4),
    "residence_since": (1, 4),
    "age": (19, 75),
    "existing_credits": (1, 4),
    "num_dependents": (1, 2),
}


STATLOG_COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount", "savings_status",
    "employment", "installment_commitment", "personal_status", "other_parties", "residence_since",
    "property_magnitude", "age", "other_payment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "class",
]  # fmt: skip

# Original UCI Statlog codes (A11, A12, ...) -> the readable OpenML labels used everywhere else.
STATLOG_CODES: dict[str, dict[str, str]] = {
    "checking_status": {"A11": "<0", "A12": "0<=X<200", "A13": ">=200", "A14": "no checking"},
    "credit_history": dict(zip([f"A3{i}" for i in range(5)], CATEGORIES["credit_history"], strict=True)),
    "purpose": dict(zip([f"A4{i}" for i in range(11)], CATEGORIES["purpose"], strict=True)),
    "savings_status": dict(zip([f"A6{i}" for i in range(1, 6)], CATEGORIES["savings_status"], strict=True)),
    "employment": dict(zip([f"A7{i}" for i in range(1, 6)], CATEGORIES["employment"], strict=True)),
    "personal_status": dict(zip([f"A9{i}" for i in range(1, 6)], CATEGORIES["personal_status"], strict=True)),
    "other_parties": dict(zip(["A101", "A102", "A103"], CATEGORIES["other_parties"], strict=True)),
    "property_magnitude": dict(zip([f"A12{i}" for i in range(1, 5)], CATEGORIES["property_magnitude"], strict=True)),
    "other_payment_plans": dict(zip(["A141", "A142", "A143"], CATEGORIES["other_payment_plans"], strict=True)),
    "housing": dict(zip(["A151", "A152", "A153"], CATEGORIES["housing"], strict=True)),
    "job": dict(zip([f"A17{i}" for i in range(1, 5)], CATEGORIES["job"], strict=True)),
    "own_telephone": {"A191": "none", "A192": "yes"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}


def load_statlog(url: str) -> pd.DataFrame:
    """Load the original UCI Statlog file (coded values) and decode it.

    Fallback when OpenML is unreachable; produces exactly the OpenML schema.
    """
    df = pd.read_csv(url, header=None, names=STATLOG_COLUMNS, sep=None, engine="python")
    for col, mapping in STATLOG_CODES.items():
        df[col] = df[col].astype(str).str.strip().map(mapping)
    df["class"] = df["class"].map({1: "good", 2: "bad"})
    return df


def load_openml(openml_id: int = 31) -> pd.DataFrame:
    """Download German Credit from OpenML (needs internet)."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=openml_id, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    for col in df.select_dtypes(include="category").columns:
        df[col] = df[col].astype(str)
    return df


def generate_synthetic(n_rows: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Generate a schema-identical synthetic dataset with a learnable signal.

    Default risk depends on checking status, credit history, duration, amount
    and savings - but deliberately NOT on sex, so fairness tests are meaningful.
    """
    rng = np.random.default_rng(random_state)
    df = pd.DataFrame({col: rng.choice(levels, size=n_rows) for col, levels in CATEGORIES.items()})

    df["duration"] = np.clip(rng.gamma(3.0, 7.0, n_rows).round(), 4, 72).astype(int)
    df["credit_amount"] = (
        np.clip(rng.lognormal(7.8, 0.75, n_rows) * (1 + df["duration"] / 48), 250, 18424).round().astype(int)
    )
    df["age"] = np.clip(rng.gamma(6.0, 6.0, n_rows).round() + 10, 19, 75).astype(int)
    for col in ["installment_commitment", "residence_since"]:
        df[col] = rng.integers(1, 5, n_rows)
    df["existing_credits"] = rng.choice([1, 2, 3, 4], n_rows, p=[0.63, 0.33, 0.03, 0.01])
    df["num_dependents"] = rng.choice([1, 2], n_rows, p=[0.85, 0.15])

    logit = (
        -1.0
        + df["checking_status"].map({"<0": 1.1, "0<=X<200": 0.6, ">=200": -0.3, "no checking": -1.2})
        + df["credit_history"].map(
            {
                "no credits/all paid": 1.0,
                "all paid": 0.8,
                "existing paid": 0.0,
                "delayed previously": 0.2,
                "critical/other existing credit": -0.6,
            }
        )
        + df["savings_status"].map(
            {
                "<100": 0.4,
                "100<=X<500": 0.2,
                "500<=X<1000": -0.3,
                ">=1000": -0.6,
                "no known savings": -0.4,
            }
        )
        + 0.03 * (df["duration"] - 20)
        + 0.00008 * (df["credit_amount"] - 3000)
        - 0.01 * (df["age"] - 35)
    )
    p_bad = 1 / (1 + np.exp(-logit))
    df["class"] = np.where(rng.random(n_rows) < p_bad, "bad", "good")
    return df


def load_raw_data(config: dict | None = None, source: str | None = None) -> pd.DataFrame:
    """Load raw data according to ``config['data']['source']``."""
    cfg = config or load_config()
    data_cfg = cfg["data"]
    source = source or data_cfg["source"]
    logger.info("Loading data from source=%s", source)

    if source == "openml":
        return load_openml(data_cfg["openml_id"])
    if source == "statlog":
        return load_statlog(data_cfg["statlog_url"])
    if source == "csv":
        return pd.read_csv(resolve_path(data_cfg["raw_path"]))
    if source == "synthetic":
        return generate_synthetic(data_cfg["synthetic_rows"], cfg["project"]["random_state"])
    raise ValueError(f"Unknown data source: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download / generate raw data and save as CSV")
    parser.add_argument("--source", choices=["openml", "statlog", "synthetic"], default="openml")
    args = parser.parse_args()
    cfg = load_config()
    df = load_raw_data(cfg, source=args.source)
    out = resolve_path(cfg["data"]["raw_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
