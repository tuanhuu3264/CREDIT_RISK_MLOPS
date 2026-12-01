"""Shared fixtures.

Model and integration tests need a trained model. By default we train a small
model on synthetic data into a temp dir (fast, offline). In CI, after training
on the real dataset, set MODEL_DIR=models to run the SAME tests against the
real artifact - that is the model validation gate.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from credit_risk.config import load_config  # noqa: E402
from credit_risk.data.ingest import generate_synthetic  # noqa: E402
from credit_risk.models.io import load_bundle  # noqa: E402


@pytest.fixture(scope="session")
def config() -> dict:
    return load_config()


@pytest.fixture()
def raw_df():
    return generate_synthetic(500, random_state=7)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, config) -> Path:
    env_dir = os.getenv("MODEL_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    from credit_risk.models.train import run_training

    out = tmp_path_factory.mktemp("model")
    run_training(config, source="synthetic", use_mlflow=False, output_dir=out)
    return out


@pytest.fixture(scope="session")
def bundle(model_dir, config):
    a = config["artifacts"]
    return load_bundle(model_dir / a["model_file"], model_dir / a["metadata_file"])


@pytest.fixture(scope="session")
def api_client(model_dir, config):
    a = config["artifacts"]
    os.environ["MODEL_PATH"] = str(model_dir / a["model_file"])
    os.environ["METADATA_PATH"] = str(model_dir / a["metadata_file"])
    os.environ["ADMIN_TOKEN"] = "test-token"
    from fastapi.testclient import TestClient

    from credit_risk.api.main import app

    with TestClient(app) as client:
        yield client
