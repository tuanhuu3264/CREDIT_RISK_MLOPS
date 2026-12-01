"""Model validation tests - quality, fairness and behavioural gates.

Run against a synthetic model by default, or a real artifact with MODEL_DIR=models.
A failure here blocks the CI pipeline, so a worse or less fair model cannot ship.
"""

import time

import numpy as np
import pytest

from credit_risk.data.ingest import generate_synthetic
from credit_risk.features.build import prepare_features

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def sample(config):
    return generate_synthetic(300, random_state=123).drop(columns=["class"])


# ---------- performance gates ----------
def test_roc_auc_above_minimum(bundle, config):
    assert bundle.metadata["metrics"]["roc_auc"] >= config["validation"]["min_roc_auc"]


def test_recall_on_defaulters_above_minimum(bundle, config):
    assert bundle.metadata["metrics"]["recall_bad"] >= config["validation"]["min_recall_bad"]


def test_model_beats_trivial_baseline(bundle):
    """Cost must be lower than 'approve everyone' (cost = 5 x default rate)."""
    m = bundle.metadata["metrics"]
    default_rate = (m["tp"] + m["fn"]) / (m["tp"] + m["fn"] + m["tn"] + m["fp"])
    assert m["business_cost"] < 5 * default_rate


# ---------- fairness gates ----------
@pytest.mark.parametrize("feature", ["sex", "age_group"])
def test_fairness_gates(bundle, config, feature):
    gate = config["fairness"]["gates"][feature]
    report = bundle.metadata["fairness"][feature]
    assert report["demographic_parity_difference"] <= gate["max_demographic_parity_difference"]
    assert report["equalized_odds_difference"] <= gate["max_equalized_odds_difference"]


# ---------- behavioural tests ----------
def _proba(bundle, raw, config):
    return bundle.pipeline.predict_proba(prepare_features(raw, config))[:, 1]


def test_output_is_valid_probability(bundle, sample, config):
    p = _proba(bundle, sample, config)
    assert ((p >= 0) & (p <= 1)).all()


def test_predictions_are_deterministic(bundle, sample, config):
    np.testing.assert_allclose(_proba(bundle, sample, config), _proba(bundle, sample, config), rtol=1e-12)


@pytest.mark.parametrize(
    "column,values",
    [
        ("personal_status", ["male single", "female div/dep/mar"]),
        ("foreign_worker", ["yes", "no"]),
    ],
)
def test_invariance_to_protected_attributes(bundle, sample, config, column, values):
    """Changing only a protected attribute must not change the score."""
    a, b = sample.copy(), sample.copy()
    a[column], b[column] = values
    np.testing.assert_allclose(_proba(bundle, a, config), _proba(bundle, b, config))


def test_directional_checking_account(bundle, sample, config):
    """Applicants with a negative checking balance should look riskier on average."""
    neg, none = sample.copy(), sample.copy()
    neg["checking_status"] = "<0"
    none["checking_status"] = "no checking"
    assert _proba(bundle, neg, config).mean() > _proba(bundle, none, config).mean()


def test_single_prediction_latency(bundle, sample, config):
    X = prepare_features(sample.head(1), config)
    bundle.pipeline.predict_proba(X)  # warm-up
    start = time.perf_counter()
    for _ in range(20):
        bundle.pipeline.predict_proba(X)
    assert (time.perf_counter() - start) / 20 < 0.05  # 50 ms


def test_metadata_is_complete(bundle):
    for key in ["model_version", "threshold", "metrics", "fairness", "reference_stats", "feature_columns"]:
        assert key in bundle.metadata
    assert 0 < bundle.threshold < 1


def test_shap_explanations_are_available(bundle, sample, config):
    from credit_risk.responsible_ai.explain import ShapExplainer

    X = prepare_features(sample, config)
    explainer = ShapExplainer(bundle.pipeline, bundle.background if bundle.background is not None else X)
    reasons = explainer.explain_row(X.head(1), top_k=3)
    assert len(reasons) == 3
    assert all(r["feature"] in X.columns for r in reasons)
