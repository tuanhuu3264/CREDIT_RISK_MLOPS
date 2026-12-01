import pytest
from prometheus_client import REGISTRY

from credit_risk.api.metrics import DriftTracker

pytestmark = pytest.mark.unit


def _gauge(feature: str) -> float | None:
    return REGISTRY.get_sample_value("credit_feature_drift_zscore", {"feature": feature})


def test_drift_tracker_detects_shift():
    tracker = DriftTracker({"unit_test_age": {"mean": 35.0, "std": 10.0}}, window=50, min_samples=10)
    tracker.update([{"unit_test_age": 55.0}] * 20)
    assert _gauge("unit_test_age") == pytest.approx(2.0)


def test_drift_tracker_waits_for_min_samples():
    tracker = DriftTracker({"unit_test_amount": {"mean": 100.0, "std": 10.0}}, min_samples=30)
    tracker.update([{"unit_test_amount": 500.0}] * 5)
    assert _gauge("unit_test_amount") is None
