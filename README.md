# Credit Risk Assessment: End-to-End ML System

> DDM501 AI in Production, Final Project (Topic 4: Credit Risk Assessment)

An automated credit-scoring service for loan applications. It predicts the **probability that an applicant defaults**. It turns that probability into an **approve / reject decision** using a cost-optimal threshold, and it **explains every decision** with SHAP. The system also covers the rest of the production lifecycle: data validation, experiment tracking, containerised serving, monitoring with alerting, fairness auditing and CI/CD quality gates.

| Layer | Tech |
|---|---|
| Data & features | pandas, scikit-learn, **Pandera** (data contract) |
| Models | Random Forest (default), XGBoost, Logistic Regression |
| Experiment tracking | **MLflow** (tracking + model registry) |
| Serving | **FastAPI** + Uvicorn, OpenAPI/Swagger |
| Containers | **Docker**, **Docker Compose** (6 services) |
| Monitoring | **Prometheus**, **Grafana**, **Alertmanager** |
| Responsible AI | **SHAP**, **Fairlearn** |
| CI/CD | **GitHub Actions** (lint → test → train + gate → docker smoke test → publish) |

**Results on German Credit (real data, held-out test set of 200 applicants):**

| Metric | Value |
|---|---|
| ROC-AUC | **0.80** |
| Recall on defaulters | **0.87** |
| Business cost / applicant | **0.60** vs 1.50 for "approve everyone" (−60%) |
| Demographic parity diff, sex | **0.02** (gate ≤ 0.10) |
| Demographic parity diff, age <25 vs ≥25 | **0.17** (gate ≤ 0.30) |

---

## Quick start

### Option A: everything in Docker (recommended for the demo)

```bash
cp .env.example .env
docker compose up -d --build                       # api, mlflow, prometheus, alertmanager, grafana
docker compose --profile train run --rm trainer    # train on real data, log to MLflow, write ./models
curl -X POST -H "x-admin-token: change-me" http://localhost:8000/model/reload   # hot-load the new model
```

(`make up` and `make train-docker` do the same.) Offline? Use `DATA_SOURCE=synthetic docker compose --profile train run --rm trainer`.

| Service | URL |
|---|---|
| API docs (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 (alerts: `/alerts`) |
| Alertmanager | http://localhost:9093 |
| Grafana | http://localhost:3000 (admin / admin) → dashboard *Credit Risk* |

### Option B: local Python

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -r requirements-dev.txt
make data          # download German Credit (OpenML; `--source statlog` is a fallback mirror)
make train         # train + MLflow (sqlite:///mlflow.db)
make api           # http://localhost:8000/docs
make test          # full test suite
make mlflow-ui     # http://localhost:5000
```

### Try it

```bash
curl -X POST http://localhost:8000/predict  -H 'Content-Type: application/json' -d @examples/applicant.json
curl -X POST http://localhost:8000/explain  -H 'Content-Type: application/json' -d @examples/risky_applicant.json
curl -X POST http://localhost:8000/predict/batch -H 'Content-Type: application/json' -d @examples/batch.json
```

```json
{
  "default_probability": 0.754, "decision": "reject", "risk_level": "high", "threshold": 0.33,
  "model_version": "20261129083537",
  "top_reasons": [
    {"feature": "checking_status", "value": "<0",   "shap_value": 0.083,  "direction": "increases_risk"},
    {"feature": "duration",        "value": 48,     "shap_value": 0.046,  "direction": "increases_risk"},
    {"feature": "monthly_payment", "value": 187.5,  "shap_value": -0.033, "direction": "decreases_risk"}
  ]
}
```

### Demo traffic (fills Grafana, fires alerts)

```bash
make demo-traffic                                         # normal traffic
python scripts/simulate_traffic.py --mode drift --duration 420   # → CreditFeatureDrift alert
python scripts/simulate_traffic.py --mode risky --duration 600   # → CreditHighRejectionRate alert
docker compose stop api                                   # → CreditAPIDown alert after 1 min
```

---

## Repository layout

```
├── configs/config.yaml          # single source of truth: features, model, gates, paths
├── src/credit_risk/
│   ├── data/        ingest.py (OpenML / UCI / CSV / synthetic), schema.py (Pandera contract)
│   ├── features/    build.py (feature engineering + sklearn preprocessing)
│   ├── models/      train.py (pipeline + MLflow), evaluate.py (metrics, cost threshold), io.py
│   ├── responsible_ai/ fairness.py (Fairlearn), explain.py (SHAP)
│   └── api/         main.py (FastAPI), schemas.py (Pydantic), metrics.py (Prometheus + drift)
├── tests/           unit/ data/ model/ integration/
├── monitoring/      prometheus/ (scrape + alert rules), alertmanager/, grafana/ (provisioned)
├── scripts/         simulate_traffic.py
├── examples/        sample requests
├── docs/            problem_definition.md, responsible_ai.md, user_guide.md, openapi.json
├── Dockerfile, docker/mlflow.Dockerfile, docker-compose.yml
├── .github/workflows/ci.yml
├── ARCHITECTURE.md, CONTRIBUTING.md
└── requirements.txt, requirements-dev.txt, Makefile, pyproject.toml
```

## Documentation

| Rubric part | Where |
|---|---|
| A. Problem definition & requirements | [docs/problem_definition.md](docs/problem_definition.md) |
| B. System design & architecture | [ARCHITECTURE.md](ARCHITECTURE.md) |
| C. Implementation | `src/`, `monitoring/`, `docker-compose.yml` |
| D. Testing & CI/CD | `tests/`, [.github/workflows/ci.yml](.github/workflows/ci.yml) |
| E. Responsible AI | [docs/responsible_ai.md](docs/responsible_ai.md) |
| F. Documentation | this README, `/docs` (Swagger), [docs/user_guide.md](docs/user_guide.md) |
| Team roles | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Dataset

[Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (UCI; OpenML id 31). It has 1,000 applicants, 20 attributes and a 30% default rate, and comes with a published cost matrix (approving a defaulter costs 5× rejecting a good client). It is downloaded at runtime and never committed.
