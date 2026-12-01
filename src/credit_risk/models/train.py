"""Training pipeline.

    python -m credit_risk.models.train                       # config defaults (OpenML)
    python -m credit_risk.models.train --source synthetic    # offline
    python -m credit_risk.models.train --model-type logistic_regression

Steps: ingest -> validate (Pandera) -> feature engineering -> split ->
fit -> cost-optimal threshold -> evaluate -> fairness audit -> SHAP ->
save bundle -> log everything to MLflow (and register the model).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from credit_risk.config import load_config, resolve_path
from credit_risk.data.ingest import load_raw_data
from credit_risk.data.schema import validate_raw
from credit_risk.features.build import (
    add_sensitive_attributes,
    build_preprocessor,
    encode_target,
    prepare_features,
)
from credit_risk.models.evaluate import compute_metrics, find_optimal_threshold
from credit_risk.models.io import default_paths, save_bundle
from credit_risk.responsible_ai.explain import ShapExplainer
from credit_risk.responsible_ai.fairness import check_fairness_gates, fairness_report

logger = logging.getLogger(__name__)


def build_model(model_type: str, params: dict, random_state: int):
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        # No scale_pos_weight: we keep probabilities calibrated and handle the
        # asymmetric cost through the decision threshold instead.
        return XGBClassifier(**params, random_state=random_state, n_jobs=-1)
    if model_type == "logistic_regression":
        return LogisticRegression(**params, random_state=random_state)
    if model_type == "random_forest":
        return RandomForestClassifier(**params, random_state=random_state, n_jobs=-1)
    raise ValueError(f"Unknown model type: {model_type}")


def split_data(X, y, sensitive, cfg):
    rs = cfg["project"]["random_state"]
    X_tmp, X_test, y_tmp, y_test, s_tmp, s_test = train_test_split(
        X, y, sensitive, test_size=cfg["data"]["test_size"], stratify=y, random_state=rs
    )
    X_train, X_val, y_train, y_val, s_train, s_val = train_test_split(
        X_tmp, y_tmp, s_tmp, test_size=cfg["data"]["val_size"], stratify=y_tmp, random_state=rs
    )
    return (X_train, y_train, s_train), (X_val, y_val, s_val), (X_test, y_test, s_test)


def reference_statistics(X: pd.DataFrame, numeric_cols: list[str]) -> dict:
    """Training-time feature stats - used by the API for drift monitoring."""
    return {
        col: {
            "mean": float(X[col].mean()),
            "std": float(X[col].std()),
            "p05": float(X[col].quantile(0.05)),
            "p95": float(X[col].quantile(0.95)),
        }
        for col in numeric_cols
    }


def run_training(
    config: dict | None = None,
    source: str | None = None,
    model_type: str | None = None,
    use_mlflow: bool = True,
    output_dir: Path | None = None,
) -> dict:
    cfg = config or load_config()
    model_type = model_type or cfg["model"]["type"]
    rs = cfg["project"]["random_state"]
    t0 = time.time()

    # 1. Ingest + validate
    raw = load_raw_data(cfg, source=source)
    raw = validate_raw(raw, cfg["data"]["target"])
    logger.info("Validated %d rows", len(raw))

    # 2. Features / target / audit-only sensitive attributes
    raw = add_sensitive_attributes(raw)
    X = prepare_features(raw, cfg)
    y = encode_target(raw[cfg["data"]["target"]], cfg["data"]["positive_label"])
    sensitive = raw[cfg["fairness"]["sensitive_features"]]

    (X_tr, y_tr, _), (X_val, y_val, _), (X_te, y_te, s_te) = split_data(X, y, sensitive, cfg)

    # 3. Fit
    params = cfg["model"]["params"].get(model_type, {})
    pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor(cfg)),
            ("model", build_model(model_type, params, rs)),
        ]
    )
    pipeline.fit(X_tr, y_tr)
    # Serving scores one applicant at a time: thread pools only add latency
    # (and non-deterministic float summation order), so switch to 1 job.
    if "n_jobs" in pipeline.named_steps["model"].get_params():
        pipeline.named_steps["model"].set_params(n_jobs=1)

    # 4. Cost-optimal threshold on validation, final metrics on test
    cost_fn, cost_fp = cfg["model"]["cost_false_negative"], cfg["model"]["cost_false_positive"]
    threshold = find_optimal_threshold(y_val, pipeline.predict_proba(X_val)[:, 1], cost_fn, cost_fp)
    proba_te = pipeline.predict_proba(X_te)[:, 1]
    metrics = compute_metrics(y_te, proba_te, threshold, cost_fn, cost_fp)
    logger.info("Test metrics: %s", json.dumps({k: round(v, 4) for k, v in metrics.items()}))

    # 5. Fairness audit
    y_pred_te = (proba_te >= threshold).astype(int)
    fair = fairness_report(y_te, y_pred_te, s_te)
    violations = check_fairness_gates(fair, cfg["fairness"]["gates"])
    if violations:
        logger.warning("Fairness gate violations: %s", violations)

    # 6. Explainability
    explainer = ShapExplainer(pipeline, X_tr)
    importance = explainer.global_importance(X_te)

    # 7. Save bundle + reports
    model_path, metadata_path = default_paths(cfg)
    reports_dir = resolve_path(cfg["artifacts"]["reports_dir"])
    if output_dir is not None:
        model_path = output_dir / model_path.name
        metadata_path = output_dir / metadata_path.name
        reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    version = os.getenv("MODEL_VERSION") or datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    metadata = {
        "model_version": version,
        "model_type": model_type,
        "trained_at": datetime.now(UTC).isoformat(),
        "data_source": source or cfg["data"]["source"],
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_te)),
        "threshold": threshold,
        "metrics": metrics,
        "fairness": fair,
        "fairness_violations": violations,
        "feature_columns": list(X.columns),
        "reference_stats": reference_statistics(X_tr, numeric_cols),
        "train_default_rate": float(y_tr.mean()),
        "global_importance": importance.round(5).to_dict(),
        "training_seconds": round(time.time() - t0, 2),
    }
    background = X_tr.sample(min(100, len(X_tr)), random_state=rs)
    save_bundle(pipeline, metadata, model_path, metadata_path, background=background)
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (reports_dir / "fairness_report.json").write_text(json.dumps(fair, indent=2))
    explainer.save_summary_plot(X_te, reports_dir / "shap_importance.png")
    logger.info("Saved model to %s (version %s)", model_path, version)

    # 8. MLflow
    if use_mlflow:
        log_to_mlflow(cfg, pipeline, model_type, params, metrics, fair, metadata, X_tr, reports_dir)

    return metadata


def log_to_mlflow(cfg, pipeline, model_type, params, metrics, fair, metadata, X_sample, reports_dir) -> None:
    import mlflow
    from mlflow.models import infer_signature

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=f"{model_type}-{metadata['model_version']}") as run:
        mlflow.set_tags({"model_type": model_type, "data_source": metadata["data_source"]})
        mlflow.log_params({f"model__{k}": v for k, v in params.items()})
        mlflow.log_params(
            {
                "model_type": model_type,
                "threshold": round(metadata["threshold"], 3),
                "n_train": metadata["n_train"],
                "excluded_features": ",".join(cfg["features"]["excluded_from_model"]),
            }
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items() if isinstance(v, float)})
        for feature, r in fair.items():
            mlflow.log_metric(f"fairness_{feature}_dpd", r["demographic_parity_difference"])
            mlflow.log_metric(f"fairness_{feature}_eod", r["equalized_odds_difference"])
        mlflow.log_artifacts(str(reports_dir), artifact_path="reports")

        sample = X_sample.head(5)
        signature = infer_signature(sample, pipeline.predict_proba(sample)[:, 1])
        # MLflow 3 serialises sklearn models with skops (safer than pickle);
        # we explicitly list the types inside our own pipeline as trusted.
        import skops.io as sio

        trusted = sio.get_untrusted_types(data=sio.dumps(pipeline))
        register = tracking_uri.startswith(("http", "sqlite", "postgresql", "mysql"))
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=sample,
            skops_trusted_types=trusted,
            registered_model_name=cfg["mlflow"]["registered_model_name"] if register else None,
        )
        logger.info("Logged MLflow run %s to %s", run.info.run_id, tracking_uri)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the credit risk model")
    parser.add_argument("--source", choices=["openml", "statlog", "csv", "synthetic"], default=None)
    parser.add_argument("--model-type", choices=["xgboost", "logistic_regression", "random_forest"], default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    source = args.source or os.getenv("DATA_SOURCE") or None
    metadata = run_training(source=source, model_type=args.model_type, use_mlflow=not args.no_mlflow)
    m = metadata["metrics"]
    print(
        f"\nModel {metadata['model_version']} ({metadata['model_type']}): "
        f"ROC-AUC={m['roc_auc']:.3f}  recall_bad={m['recall_bad']:.3f}  "
        f"cost={m['business_cost']:.3f}  threshold={m['threshold']:.2f}"
    )
    if metadata["fairness_violations"]:
        print("Fairness gate violations:", *metadata["fairness_violations"], sep="\n  - ")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    main()
