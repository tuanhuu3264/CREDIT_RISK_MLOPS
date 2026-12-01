# User Guide: Deployment & Operation

## 1. Prerequisites

| Tool | Version |
|---|---|
| Docker + Docker Compose v2 | Docker 24+ |
| Python (local dev only) | 3.11 or 3.12 |
| Free ports | 8000, 5000, 9090, 9093, 3000 |
| Resources | 2 vCPU, 4 GB RAM |

## 2. Deploy the stack

```bash
git clone <repo-url> && cd credit-risk-mlops
cp .env.example .env              # change ADMIN_TOKEN and GRAFANA_PASSWORD
docker compose up -d --build
docker compose ps                 # all services "running"; api "healthy" once a model exists
```

On first start there is no model yet. The API runs in **degraded** mode: `/health` returns `"status": "degraded"`, `/predict` returns 503, and the `CreditModelNotLoaded` alert fires. Train a model next.

## 3. Train and release a model

```bash
docker compose --profile train run --rm trainer
#   -> logs run + registers a new version of "credit-risk-classifier" in MLflow
#   -> writes ./models/model.joblib, metadata.json, shap_background.csv
curl -X POST -H "x-admin-token: $ADMIN_TOKEN" http://localhost:8000/model/reload
curl http://localhost:8000/model/info
```

Options:

| Want | Command |
|---|---|
| Offline / no internet | `DATA_SOURCE=synthetic docker compose --profile train run --rm trainer` |
| OpenML down | `DATA_SOURCE=statlog ...` (UCI mirror on GitHub) |
| Your own CSV | put it at `data/raw/german_credit.csv`, then `DATA_SOURCE=csv` |
| Another algorithm | `docker compose --profile train run --rm trainer python -m credit_risk.models.train --model-type xgboost` |

**Compare runs** at http://localhost:5000. Open the experiment *credit-risk*, select runs, then **Compare**. Look at `test_roc_auc`, `test_business_cost` and `fairness_*_dpd`. The `reports/` artifact of each run contains the SHAP plot and the fairness report.

**Roll back:** keep the previous `models/` folder (or download the artifact of an older MLflow run), copy it back, and call `/model/reload`.

## 4. Use the API

Interactive docs are at http://localhost:8000/docs. Machine-readable spec: `/openapi.json` (also committed as `docs/openapi.json`).

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Score one application |
| POST | `/predict/batch` | Score up to 100 applications |
| POST | `/explain?top_k=5` | Score + top reasons (SHAP) |
| GET | `/health` | Liveness and model status |
| GET | `/model/info` | Version, metrics, threshold, top features |
| POST | `/model/reload` | Hot-reload the model (header `x-admin-token`) |
| GET | `/metrics` | Prometheus metrics |

Interpreting a response:

* `default_probability`: estimated probability of default.
* `decision`: `reject` if the probability is at or above `threshold`. The threshold minimises 5·FN + 1·FP on validation data.
* `risk_level`: `low` below 0.6 × threshold, `medium` from there up to the threshold, `high` at or above it. **Send `medium` and every `reject` to a credit officer.**

Validation errors return **422** with the offending field. Examples are in `examples/`.

## 5. Monitoring

**Grafana** (http://localhost:3000, dashboard *Credit Risk: System / Model / Business*):

| Row | Panels | What "bad" looks like |
|---|---|---|
| System | API up, model loaded, req/s, 5xx rate, p95 latency, firing alerts, latency percentiles | red stats, p95 > 0.5 s |
| Model | P(default) distribution, feature drift (std-unit shift), median P(default), served version | drift lines above ±1 |
| Business | approval rate, decisions per minute, totals | approval rate < 20% |

**Alerts** (`monitoring/prometheus/alert_rules.yml`, view at http://localhost:9090/alerts):

| Alert | Fires when | First response |
|---|---|---|
| `CreditAPIDown` (critical) | target down for 1 min | `docker compose ps`, `docker compose logs api`, restart |
| `CreditModelNotLoaded` (critical) | API has no model | train, then `/model/reload` |
| `CreditAPIHighErrorRate` (critical) | 5xx > 5% for 2 min | check logs for stack traces; roll back the model |
| `CreditAPIHighLatencyP95` (warning) | p95 > 500 ms for 2 min | check CPU limits; scale replicas |
| `CreditFeatureDrift` (warning) | a feature's rolling mean shifted > 1 training std for 5 min | confirm with the risk team; retrain on recent data |
| `CreditPredictionDistributionShift` (warning) | median P(default) > 0.6 for 10 min | same as drift |
| `CreditHighRejectionRate` (warning) | > 80% rejected over 15 min | business review; check drift and recent releases |

### Alerting

Alerts go to Alertmanager (http://localhost:9093). To receive them on Slack, uncomment `slack_configs` in `monitoring/alertmanager/alertmanager.yml`, add your webhook URL, then run `docker compose restart alertmanager`. Prometheus config changes can be hot-reloaded with `curl -X POST http://localhost:9090/-/reload`.

### Demo scenarios

```bash
python scripts/simulate_traffic.py --mode normal  --duration 120   # baseline
python scripts/simulate_traffic.py --mode drift   --duration 420   # CreditFeatureDrift after ~5 min
python scripts/simulate_traffic.py --mode risky   --duration 600   # CreditHighRejectionRate
python scripts/simulate_traffic.py --mode invalid --duration 60    # 4xx spike on the dashboard
docker compose stop api                                            # CreditAPIDown after 1 min
```

## 6. Maintenance

| Task | How |
|---|---|
| View logs | `docker compose logs -f api` |
| Stop everything | `docker compose down` (add `-v` to wipe MLflow, Prometheus and Grafana data) |
| Update dependencies | edit `requirements.txt`, then `docker compose build` |
| Change gates or features | edit `configs/config.yaml`, retrain; CI enforces the new gates |
| Back up MLflow | copy the `mlflow-data` volume (`docker run --rm -v credit-risk_mlflow-data:/d -v $PWD:/b alpine tar czf /b/mlflow.tgz /d`) |

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `trainer` fails with a network error | No internet access to OpenML. Use `DATA_SOURCE=statlog` or `synthetic`. |
| `PermissionError` writing `./models` | Set `UID`/`GID` in `.env` to your user (`id -u`, `id -g`). |
| Grafana panels show "No data" | Send traffic first; check http://localhost:9090/targets shows `credit-api` UP. |
| MLflow "Invalid Host header" | Access it via `localhost:5000`, or add your host to `--allowed-hosts` in `docker/mlflow.Dockerfile`. |
| Training warns about fairness gate violations | The model is saved but **CI will block it**. See `docs/responsible_ai.md`. |
