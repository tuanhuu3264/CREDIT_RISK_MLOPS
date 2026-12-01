"""Model evaluation: ML metrics, cost-optimal threshold, business cost."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def business_cost(y_true, y_pred, cost_fn: float = 5.0, cost_fp: float = 1.0) -> float:
    """Average cost per applicant. FN = approved a defaulter, FP = rejected a good client."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((cost_fn * fn + cost_fp * fp) / len(y_true))


def find_optimal_threshold(y_true, proba, cost_fn: float = 5.0, cost_fp: float = 1.0) -> float:
    """Pick the decision threshold that minimises expected business cost."""
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = [business_cost(y_true, (proba >= t).astype(int), cost_fn, cost_fp) for t in thresholds]
    return float(thresholds[int(np.argmin(costs))])


def compute_metrics(y_true, proba, threshold: float, cost_fn: float = 5.0, cost_fp: float = 1.0) -> dict:
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "precision_bad": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_bad": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_bad": float(f1_score(y_true, y_pred, zero_division=0)),
        "approval_rate": float(1 - y_pred.mean()),
        "business_cost": business_cost(y_true, y_pred, cost_fn, cost_fp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }
