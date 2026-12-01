"""Model explainability with SHAP.

* Global: mean |SHAP| per original feature + summary plot (saved at training time).
* Local:  per-applicant top reasons, served by the ``/explain`` API endpoint
          (this is what a loan officer - or a regulator - would ask for).

One-hot columns are aggregated back to their original feature, so
``purpose_new car`` and ``purpose_education`` both count towards ``purpose``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


class ShapExplainer:
    def __init__(self, pipeline: Pipeline, background: pd.DataFrame, max_background: int = 100):
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocess"]
        self.model = pipeline.named_steps["model"]
        self.original_columns = list(background.columns)
        self.output_names = list(self.preprocessor.get_feature_names_out())
        self._mapping = self._map_to_original(self.output_names, self.original_columns)

        bg = self.preprocessor.transform(background.head(max_background))
        model_name = type(self.model).__name__
        if model_name in {"XGBClassifier", "RandomForestClassifier"}:
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.LinearExplainer(self.model, bg)

    @staticmethod
    def _map_to_original(output_names: list[str], original: list[str]) -> list[str]:
        mapping = []
        by_length = sorted(original, key=len, reverse=True)
        for name in output_names:
            stripped = name.split("__", 1)[-1]
            match = next((c for c in by_length if stripped == c or stripped.startswith(c + "_")), stripped)
            mapping.append(match)
        return mapping

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.preprocessor.transform(X)
        values = self.explainer.shap_values(Xt)
        if isinstance(values, list):  # older shap: list per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:  # (n, features, classes)
            values = values[:, :, 1]
        return values

    def aggregated(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP values aggregated to original feature names (n_rows x n_original)."""
        values = pd.DataFrame(self.shap_values(X), columns=self.output_names)
        return values.T.groupby(self._mapping, sort=False).sum().T

    def explain_row(self, X: pd.DataFrame, top_k: int = 5) -> list[dict]:
        """Top-k reasons for a single applicant. Positive = pushes towards DEFAULT."""
        agg = self.aggregated(X.head(1)).iloc[0]
        top = agg.reindex(agg.abs().sort_values(ascending=False).index).head(top_k)
        row = X.iloc[0]
        return [
            {
                "feature": feat,
                "value": row[feat].item() if hasattr(row[feat], "item") else row[feat],
                "shap_value": round(float(val), 4),
                "direction": "increases_risk" if val > 0 else "decreases_risk",
            }
            for feat, val in top.items()
        ]

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        return self.aggregated(X).abs().mean().sort_values(ascending=False)

    def save_summary_plot(self, X: pd.DataFrame, path: Path) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        importance = self.global_importance(X).head(15)[::-1]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(importance.index, importance.values, color="#3b6ea5")
        ax.set_xlabel("mean |SHAP value| (impact on predicted default risk)")
        ax.set_title("Global feature importance (SHAP)")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
        plt.close(fig)
