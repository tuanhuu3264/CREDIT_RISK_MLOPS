"""Fairness auditing with Fairlearn.

In credit scoring the "favourable outcome" is APPROVAL (predicted good, y_pred == 0).
We report per-group approval rate, TPR/FPR on the default class, and two
summary gaps used as quality gates:

* demographic parity difference - gap in approval rates between groups
* equalized odds difference     - max gap in TPR or FPR between groups
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    true_positive_rate,
)


def _approval_rate(y_true, y_pred) -> float:
    return float(1 - np.mean(y_pred))


def fairness_report(y_true, y_pred, sensitive: pd.DataFrame) -> dict:
    """Return a JSON-serialisable fairness report for each sensitive feature."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    report: dict[str, dict] = {}

    for col in sensitive.columns:
        groups = sensitive[col].astype(str).to_numpy()
        frame = MetricFrame(
            metrics={
                "approval_rate": _approval_rate,
                "tpr_bad": true_positive_rate,
                "fpr_bad": false_positive_rate,
                "count": lambda yt, yp: float(len(yt)),
            },
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=groups,
        )
        report[col] = {
            "by_group": frame.by_group.round(4).to_dict(orient="index"),
            "demographic_parity_difference": float(
                demographic_parity_difference(y_true, y_pred, sensitive_features=groups)
            ),
            "equalized_odds_difference": float(equalized_odds_difference(y_true, y_pred, sensitive_features=groups)),
        }
    return report


def check_fairness_gates(report: dict, gates: dict[str, dict]) -> list[str]:
    """Return a list of human-readable violations (empty list = pass).

    ``gates`` maps feature -> {"max_demographic_parity_difference", "max_equalized_odds_difference"}.
    """
    violations = []
    for feature, r in report.items():
        if feature not in gates:
            continue
        max_dpd = gates[feature]["max_demographic_parity_difference"]
        max_eod = gates[feature]["max_equalized_odds_difference"]
        if r["demographic_parity_difference"] > max_dpd:
            violations.append(
                f"{feature}: demographic parity diff {r['demographic_parity_difference']:.3f} > {max_dpd}"
            )
        if r["equalized_odds_difference"] > max_eod:
            violations.append(f"{feature}: equalized odds diff {r['equalized_odds_difference']:.3f} > {max_eod}")
    return violations
