import numpy as np
import pandas as pd
import pytest

from credit_risk.responsible_ai.fairness import check_fairness_gates, fairness_report

pytestmark = pytest.mark.unit


def test_fair_predictions_have_zero_gap():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_pred = y_true.copy()
    s = pd.DataFrame({"sex": ["m", "m", "m", "m", "f", "f", "f", "f"]})
    r = fairness_report(y_true, y_pred, s)
    assert r["sex"]["demographic_parity_difference"] == pytest.approx(0.0)
    assert (
        check_fairness_gates(
            r, {"sex": {"max_demographic_parity_difference": 0.1, "max_equalized_odds_difference": 0.1}}
        )
        == []
    )


def test_biased_predictions_violate_gate():
    y_true = np.zeros(8, dtype=int)
    # every woman rejected, every man approved
    y_pred = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = pd.DataFrame({"sex": ["m"] * 4 + ["f"] * 4})
    r = fairness_report(y_true, y_pred, s)
    assert r["sex"]["demographic_parity_difference"] == pytest.approx(1.0)
    assert r["sex"]["by_group"]["f"]["approval_rate"] == 0.0
    assert (
        len(
            check_fairness_gates(
                r, {"sex": {"max_demographic_parity_difference": 0.2, "max_equalized_odds_difference": 1.0}}
            )
        )
        == 1
    )
