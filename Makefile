.PHONY: help install data train train-offline api test test-unit test-data test-model test-integration lint format up down train-docker logs demo-traffic demo-drift clean

PY ?= python
export PYTHONPATH := src
export MLFLOW_DISABLE_AGENT_HINT := 1

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:  ## Install dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

data:  ## Download German Credit from OpenML to data/raw
	$(PY) -m credit_risk.data.ingest --source openml

train:  ## Train on real data (OpenML), log to local MLflow (sqlite)
	$(PY) -m credit_risk.models.train

train-offline:  ## Train on synthetic data (no internet needed)
	$(PY) -m credit_risk.models.train --source synthetic

api:  ## Run the API locally with hot reload
	uvicorn credit_risk.api.main:app --reload --port 8000

mlflow-ui:  ## Open the local MLflow UI on :5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test:  ## Run the full test suite
	$(PY) -m pytest -v

test-unit:
	$(PY) -m pytest -m unit -v
test-data:
	$(PY) -m pytest -m data -v
test-model:
	$(PY) -m pytest -m model -v
test-integration:
	$(PY) -m pytest -m integration -v

lint:  ## Lint with ruff
	ruff check src tests scripts
	ruff format --check src tests scripts

format:  ## Auto-format
	ruff check --fix src tests scripts
	ruff format src tests scripts

up:  ## Start the whole stack (api, mlflow, prometheus, alertmanager, grafana)
	docker compose up -d --build

train-docker:  ## Train inside docker, log to the MLflow container, then hot-reload the API
	docker compose --profile train run --rm trainer
	curl -s -X POST -H "x-admin-token: $${ADMIN_TOKEN:-change-me}" http://localhost:8000/model/reload

down:  ## Stop the stack
	docker compose down

logs:
	docker compose logs -f api

demo-traffic:  ## Normal traffic for 2 minutes
	$(PY) scripts/simulate_traffic.py --mode normal --duration 120

demo-drift:  ## Drifted traffic - triggers CreditFeatureDrift after ~5 min
	$(PY) scripts/simulate_traffic.py --mode drift --duration 420

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ reports/*.png
