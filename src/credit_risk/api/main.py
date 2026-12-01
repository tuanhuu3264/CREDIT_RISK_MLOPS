"""FastAPI model-serving service.

Run locally:   uvicorn credit_risk.api.main:app --reload
Swagger UI:    http://localhost:8000/docs
Prometheus:    http://localhost:8000/metrics
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request, status
from prometheus_fastapi_instrumentator import Instrumentator

from credit_risk import __version__
from credit_risk.api.metrics import (
    DEFAULT_PROBABILITY,
    INFERENCE_LATENCY,
    MODEL_INFO,
    MODEL_LOADED,
    PREDICTION_ERRORS,
    PREDICTIONS,
    DriftTracker,
)
from credit_risk.api.schemas import (
    Applicant,
    BatchRequest,
    BatchResponse,
    ExplanationResponse,
    HealthResponse,
    PredictionResponse,
)
from credit_risk.config import load_config
from credit_risk.features.build import prepare_features
from credit_risk.models.io import ModelBundle, load_bundle

logger = logging.getLogger("credit_risk.api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class ModelService:
    """Holds the loaded model, the SHAP explainer and the drift tracker."""

    def __init__(self) -> None:
        self.bundle: ModelBundle | None = None
        self.explainer = None
        self.drift: DriftTracker | None = None
        self.config = load_config()

    def load(self) -> None:
        model_path = os.getenv("MODEL_PATH")
        metadata_path = os.getenv("METADATA_PATH")
        try:
            self.bundle = load_bundle(model_path, metadata_path)
        except FileNotFoundError:
            logger.error("No model found - train one first (make train). API starts in degraded mode.")
            self.bundle = None
            MODEL_LOADED.set(0)
            return
        self.explainer = None  # built lazily on first /explain
        self.drift = DriftTracker(self.bundle.metadata.get("reference_stats", {}))
        MODEL_INFO.clear()
        MODEL_INFO.labels(version=self.bundle.version, model_type=self.bundle.metadata.get("model_type", "?")).set(1)
        MODEL_LOADED.set(1)
        logger.info("Loaded model version %s", self.bundle.version)

    @property
    def ready(self) -> bool:
        return self.bundle is not None

    def _require(self) -> ModelBundle:
        if self.bundle is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model not loaded")
        return self.bundle

    def predict(self, applicants: list[Applicant]) -> tuple[list[PredictionResponse], pd.DataFrame]:
        bundle = self._require()
        raw = pd.DataFrame([a.model_dump() for a in applicants])
        X = prepare_features(raw, self.config)
        start = time.perf_counter()
        proba = bundle.pipeline.predict_proba(X)[:, 1]
        INFERENCE_LATENCY.observe(time.perf_counter() - start)

        results = []
        for p in proba:
            decision = "reject" if p >= bundle.threshold else "approve"
            risk = "low" if p < bundle.threshold * 0.6 else ("medium" if p < bundle.threshold else "high")
            PREDICTIONS.labels(decision=decision).inc()
            DEFAULT_PROBABILITY.observe(float(p))
            results.append(
                PredictionResponse(
                    default_probability=round(float(p), 4),
                    decision=decision,
                    risk_level=risk,
                    threshold=round(bundle.threshold, 4),
                    model_version=bundle.version,
                )
            )
        if self.drift:
            self.drift.update(X.to_dict(orient="records"))
        return results, X

    def explain(self, X: pd.DataFrame, top_k: int) -> list[dict]:
        bundle = self._require()
        if self.explainer is None:
            from credit_risk.responsible_ai.explain import ShapExplainer

            background = bundle.background if bundle.background is not None else X
            self.explainer = ShapExplainer(bundle.pipeline, background)
        return self.explainer.explain_row(X, top_k=top_k)


service = ModelService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.load()
    yield


app = FastAPI(
    title="Credit Risk Assessment API",
    description=(
        "Scores loan applications with a probability of default, returns an approve/reject decision "
        "using a cost-optimal threshold, and explains each decision with SHAP.\n\n"
        "**Responsible AI:** `personal_status` (sex) and `foreign_worker` are accepted for auditing "
        "but are never used as model inputs."
    ),
    version=__version__,
    lifespan=lifespan,
    contact={"name": "DDM501 Team"},
    openapi_tags=[
        {"name": "prediction", "description": "Credit scoring"},
        {"name": "explainability", "description": "Why did the model decide this?"},
        {"name": "ops", "description": "Health, model info, reload"},
    ],
)

Instrumentator(excluded_handlers=["/metrics", "/health"]).instrument(app).expose(
    app, include_in_schema=True, tags=["ops"]
)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception:
        PREDICTION_ERRORS.labels(endpoint=request.url.path).inc()
        logger.exception("Unhandled error on %s", request.url.path)
        raise


@app.get("/", tags=["ops"])
def root() -> dict:
    return {"service": "credit-risk-api", "version": __version__, "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if service.ready else "degraded",
        model_loaded=service.ready,
        model_version=service.bundle.version if service.bundle else None,
    )


@app.get("/model/info", tags=["ops"])
def model_info() -> dict:
    bundle = service._require()
    m = bundle.metadata
    return {
        "model_version": m["model_version"],
        "model_type": m["model_type"],
        "trained_at": m["trained_at"],
        "threshold": m["threshold"],
        "metrics": m["metrics"],
        "fairness_violations": m.get("fairness_violations", []),
        "top_features": dict(list(m.get("global_importance", {}).items())[:10]),
    }


@app.post("/model/reload", tags=["ops"])
def reload_model(x_admin_token: str | None = Header(default=None)) -> dict:
    """Hot-reload the model from disk (after retraining). Protected if ADMIN_TOKEN is set."""
    expected = os.getenv("ADMIN_TOKEN")
    if expected and x_admin_token != expected:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid admin token")
    service.load()
    return {"reloaded": service.ready, "model_version": service.bundle.version if service.bundle else None}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(applicant: Applicant) -> PredictionResponse:
    try:
        results, _ = service.predict([applicant])
    except HTTPException:
        raise
    except Exception as exc:
        PREDICTION_ERRORS.labels(endpoint="/predict").inc()
        logger.exception("Prediction failed")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Prediction failed") from exc
    return results[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(batch: BatchRequest) -> BatchResponse:
    try:
        results, _ = service.predict(batch.applicants)
    except HTTPException:
        raise
    except Exception as exc:
        PREDICTION_ERRORS.labels(endpoint="/predict/batch").inc()
        logger.exception("Batch prediction failed")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Prediction failed") from exc
    return BatchResponse(predictions=results)


@app.post("/explain", response_model=ExplanationResponse, tags=["explainability"])
def explain(applicant: Applicant, top_k: int = 5) -> ExplanationResponse:
    """Prediction plus the top-k features that drove it.

    `shap_value` is in model-output units (probability for random forest,
    log-odds for XGBoost); positive values push towards default.
    """
    try:
        results, X = service.predict([applicant])
        reasons = service.explain(X, top_k=top_k)
    except HTTPException:
        raise
    except Exception as exc:
        PREDICTION_ERRORS.labels(endpoint="/explain").inc()
        logger.exception("Explanation failed")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Explanation failed") from exc
    return ExplanationResponse(**results[0].model_dump(), top_reasons=reasons)
