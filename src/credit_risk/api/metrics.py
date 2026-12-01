"""Custom Prometheus metrics (on top of the standard HTTP metrics).

Three layers, matching the three levels of success metrics:
* system   - inference latency, errors, model loaded
* model    - probability distribution, feature drift z-scores
* business - approve / reject counts (approval rate)
"""

from __future__ import annotations

from collections import deque

import numpy as np
from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("credit_predictions_total", "Number of credit decisions", ["decision"])
PREDICTION_ERRORS = Counter("credit_prediction_errors_total", "Errors raised during inference", ["endpoint"])
DEFAULT_PROBABILITY = Histogram(
    "credit_default_probability",
    "Distribution of predicted default probability",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
INFERENCE_LATENCY = Histogram(
    "credit_inference_seconds",
    "Model inference time (excluding HTTP overhead)",
    buckets=[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
MODEL_LOADED = Gauge("credit_model_loaded", "1 if a model is loaded and serving")
MODEL_INFO = Gauge("credit_model_info", "Currently served model", ["version", "model_type"])
FEATURE_DRIFT = Gauge(
    "credit_feature_drift_zscore",
    "Rolling-window mean of an input feature vs. training mean, in training std units",
    ["feature"],
)
DRIFT_WINDOW_SIZE = Gauge("credit_drift_window_size", "Requests currently in the drift window")


class DriftTracker:
    """Keeps the last N inputs and exports a z-score per numeric feature.

    z = (mean_window - mean_train) / (std_train / sqrt(n))  would be a proper test;
    for readability on a dashboard we export the simpler (mean_window - mean_train) / std_train,
    i.e. the shift in units of training standard deviation.
    """

    def __init__(self, reference_stats: dict, window: int = 200, min_samples: int = 30):
        self.reference = reference_stats
        self.min_samples = min_samples
        self.buffers = {f: deque(maxlen=window) for f in reference_stats}

    def update(self, rows: list[dict]) -> None:
        for row in rows:
            for feature, buf in self.buffers.items():
                if feature in row and row[feature] is not None:
                    buf.append(float(row[feature]))
        for feature, buf in self.buffers.items():
            DRIFT_WINDOW_SIZE.set(len(buf))
            if len(buf) < self.min_samples:
                continue
            ref = self.reference[feature]
            std = ref["std"] or 1.0
            FEATURE_DRIFT.labels(feature=feature).set((np.mean(buf) - ref["mean"]) / std)
