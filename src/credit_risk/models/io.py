"""Saving / loading the model bundle (pipeline + metadata)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_risk.config import load_config, resolve_path


@dataclass
class ModelBundle:
    pipeline: Pipeline
    metadata: dict
    background: pd.DataFrame | None = None  # sample of training features for SHAP

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])

    @property
    def version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))


def default_paths(config: dict | None = None) -> tuple[Path, Path]:
    cfg = config or load_config()
    a = cfg["artifacts"]
    model_dir = resolve_path(a["model_dir"])
    return model_dir / a["model_file"], model_dir / a["metadata_file"]


BACKGROUND_FILE = "shap_background.csv"


def save_bundle(
    pipeline: Pipeline,
    metadata: dict,
    model_path: Path,
    metadata_path: Path,
    background: pd.DataFrame | None = None,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    if background is not None:
        background.to_csv(model_path.parent / BACKGROUND_FILE, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def load_bundle(model_path: str | Path | None = None, metadata_path: str | Path | None = None) -> ModelBundle:
    default_model, default_meta = default_paths()
    model_path = Path(model_path or default_model)
    metadata_path = Path(metadata_path or default_meta)
    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    bg_path = model_path.parent / BACKGROUND_FILE
    background = pd.read_csv(bg_path) if bg_path.exists() else None
    return ModelBundle(pipeline=pipeline, metadata=metadata, background=background)
