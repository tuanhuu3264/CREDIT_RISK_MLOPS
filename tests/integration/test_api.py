"""API integration tests: real app, real model, HTTP via TestClient."""

import copy

import pytest

from credit_risk.api.schemas import EXAMPLE_APPLICANT

pytestmark = pytest.mark.integration


def applicant(**overrides):
    a = copy.deepcopy(EXAMPLE_APPLICANT)
    a.update(overrides)
    return a


def test_root(api_client):
    assert api_client.get("/").json()["docs"] == "/docs"


def test_health(api_client):
    body = api_client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_openapi_docs_available(api_client):
    spec = api_client.get("/openapi.json").json()
    assert "/predict" in spec["paths"]
    assert api_client.get("/docs").status_code == 200


def test_model_info(api_client):
    body = api_client.get("/model/info").json()
    assert {"model_version", "threshold", "metrics"} <= body.keys()


def test_predict_valid(api_client):
    r = api_client.post("/predict", json=applicant())
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1
    assert body["decision"] in {"approve", "reject"}
    assert body["risk_level"] in {"low", "medium", "high"}
    assert (body["decision"] == "reject") == (body["default_probability"] >= body["threshold"])


def test_predict_without_protected_attributes(api_client):
    a = applicant()
    a.pop("personal_status")
    a.pop("foreign_worker")
    assert api_client.post("/predict", json=a).status_code == 200


@pytest.mark.parametrize("field,value", [("age", 10), ("purpose", "crypto"), ("duration", -1), ("credit_amount", 0)])
def test_predict_rejects_invalid_input(api_client, field, value):
    assert api_client.post("/predict", json=applicant(**{field: value})).status_code == 422


def test_predict_missing_field(api_client):
    a = applicant()
    a.pop("checking_status")
    assert api_client.post("/predict", json=a).status_code == 422


def test_batch_predict(api_client):
    r = api_client.post("/predict/batch", json={"applicants": [applicant(), applicant(age=60)]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2


def test_batch_limit(api_client):
    r = api_client.post("/predict/batch", json={"applicants": [applicant()] * 101})
    assert r.status_code == 422


def test_explain(api_client):
    r = api_client.post("/explain?top_k=4", json=applicant())
    assert r.status_code == 200
    reasons = r.json()["top_reasons"]
    assert len(reasons) == 4
    assert {"feature", "shap_value", "direction"} <= reasons[0].keys()


def test_metrics_endpoint_exposes_custom_metrics(api_client):
    api_client.post("/predict", json=applicant())
    text = api_client.get("/metrics").text
    for name in [
        "credit_predictions_total",
        "credit_default_probability_bucket",
        "credit_inference_seconds_bucket",
        "credit_model_loaded 1.0",
        "http_requests_total",
    ]:
        assert name in text


def test_reload_requires_token(api_client):
    assert api_client.post("/model/reload").status_code == 401
    r = api_client.post("/model/reload", headers={"x-admin-token": "test-token"})
    assert r.status_code == 200 and r.json()["reloaded"] is True


def test_degraded_mode_without_model(api_client, monkeypatch, tmp_path):
    from credit_risk.api.main import service

    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    monkeypatch.setenv("METADATA_PATH", str(tmp_path / "missing.json"))
    service.load()
    try:
        assert api_client.get("/health").json()["status"] == "degraded"
        assert api_client.post("/predict", json=applicant()).status_code == 503
    finally:
        monkeypatch.undo()
        service.load()
        assert service.ready
