import numpy as np
import pytest

from credit_risk.models.evaluate import business_cost, compute_metrics, find_optimal_threshold

pytestmark = pytest.mark.unit


def test_business_cost_weights_false_negatives():
    y_true = np.array([1, 0, 1, 0])
    # one FN (cost 5) + one FP (cost 1) over 4 applicants
    y_pred = np.array([0, 1, 1, 0])
    assert business_cost(y_true, y_pred, cost_fn=5, cost_fp=1) == pytest.approx(6 / 4)


def test_optimal_threshold_is_low_when_fn_is_expensive():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    proba = np.clip(0.3 * y + rng.normal(0.35, 0.2, 2000), 0, 1)
    t_expensive_fn = find_optimal_threshold(y, proba, cost_fn=5, cost_fp=1)
    t_cheap_fn = find_optimal_threshold(y, proba, cost_fn=1, cost_fp=5)
    assert t_expensive_fn < t_cheap_fn


def test_compute_metrics_keys_and_ranges():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    m = compute_metrics(y, p, threshold=0.5)
    for key in ["roc_auc", "recall_bad", "precision_bad", "business_cost", "approval_rate"]:
        assert key in m
    assert 0 <= m["roc_auc"] <= 1
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == 4
