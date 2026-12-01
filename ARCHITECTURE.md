# B. System Design & Architecture

> **Status: skeleton.** Structure, diagrams and decisions are final. Items marked `TODO` need measurements from the implemented pipeline or a team decision.
> Requirements referenced here (UC-xx, FR-x, NFR-x) are defined in [docs/problem_definition.md](docs/problem_definition.md).

## 0. Design principles

1. **One code path for training and serving.** Features are computed by the same functions and read from the same tables in both, so there is no training–serving skew.
2. **A contract at every boundary.** Data is checked when it enters (ingest), when it is cleaned (ETL) and when a request arrives (API). Bad data is rejected loudly and never silently dropped.
3. **Immutable raw data and full lineage.** Delivered files are never modified. Every served model traces back to one MLflow run, one ingest batch and one file hash.
4. **A human in the loop for releases.** Automation detects and reports; a person decides to retrain and release. This follows from the high-risk status of credit scoring (Part A, §5.4).
5. **Scale by swapping transport, not rewriting the core.** The ingest core stays the same from a local folder to object storage to streaming (§9).

## 1. High-level architecture

```mermaid
flowchart LR
    subgraph SRC["Source systems (simulated)"]
        UP["Upstream batch<br/>scripts/upstream_drop.py"]
        LOS["Loan origination /<br/>sales channel"]
    end

    subgraph ING["Ingest (batch)"]
        INBOX[/"data/inbox<br/>zip + .sha256 + .ready"/]
        CHK{{"integrity +<br/>structural contract"}}
        REJ[/"data/rejected<br/>+ report"/]
        ARC[/"data/archive"/]
    end

    subgraph ETL["ETL"]
        INT[("data/interim<br/>typed Parquet")]
        CLEAN["clean + validate<br/>(Pandera)"]
        AGG["aggregate history<br/>bureau, previous_application"]
        PROC[("data/processed<br/>train.parquet<br/>history_features.parquet")]
    end

    subgraph ML["Training"]
        TR["train + threshold +<br/>fairness + SHAP"]
        MLF[("MLflow<br/>tracking + registry")]
        BUNDLE[("model bundle<br/>model + metadata +<br/>history_features")]
    end

    subgraph SERVE["Serving"]
        API["FastAPI<br/>credit-risk-api"]
    end

    subgraph OBS["Observability"]
        PROM["Prometheus"] --> GRAF["Grafana"]
        PROM --> AM["Alertmanager"]
    end

    UP --> INBOX --> CHK
    CHK -- fail --> REJ
    CHK -- pass --> ARC --> INT --> CLEAN --> AGG --> PROC
    PROC --> TR --> MLF
    TR --> BUNDLE -->|"volume mount,<br/>POST /model/reload"| API
    LOS -->|"REST JSON"| API
    API -->|"/metrics"| PROM
```

### Containers (`docker-compose.yml`)

| Service | Image | Role | Lifecycle |
|---|---|---|---|
| `api` | `credit-risk-api` | Scoring, explanations, metrics | Long-running |
| `trainer` | `credit-risk-api` | Ingest → ETL → train → register | One-off job (`train` profile) |
| `mlflow` | `credit-risk-mlflow` | Experiment tracking and model registry | Long-running |
| `prometheus` | `prom/prometheus` | Scrape metrics, evaluate alert rules | Long-running |
| `alertmanager` | `prom/alertmanager` | Route alerts | Long-running |
| `grafana` | `grafana/grafana` | Dashboards (provisioned as code) | Long-running |

`TODO(decide)`: should ingest and ETL run in the `trainer` service, or in a separate `pipeline` service under the same profile?

## 2. Components and responsibilities

| Component | Code | Responsibility | Owner |
|---|---|---|---|
| Config | `configs/config.yaml`, `config.py` | Single source of truth: tables and contracts, features, model parameters, cost ratio, gates, paths | All |
| Ingest | `src/credit_risk/data/` (`ingest.py`, `sources.py`, `contract.py`, `dtypes.py`, `manifest.py`, `synthetic.py`) | Pick up batches, check integrity and structure, convert CSV to typed Parquet, write the manifest | Member 1 |
| ETL | `src/credit_risk/etl/` (`clean.py`, `aggregate.py`, `build.py`) | Clean values, aggregate the history tables, build the training set and history features | Member 1 |
| Features | `src/credit_risk/features/build.py` | Application-level features, shared by training and the API | Member 1 |
| Training | `src/credit_risk/models/` | Split, fit, cost-optimal threshold, evaluation, MLflow logging, bundle | Member 1 |
| Responsible AI | `src/credit_risk/responsible_ai/` | Fairness audit and gates (Fairlearn), explanations (SHAP) | Member 4 |
| Serving | `src/credit_risk/api/` (+ `features_lookup.py`) | Validate requests, look up history features, score, explain, export metrics | Member 2 |
| Monitoring | `monitoring/` | Scrape config, alert rules, Alertmanager routes, Grafana dashboards | Member 3 |
| Simulators | `scripts/upstream_drop.py`, `scripts/simulate_traffic.py` | Act as the upstream system (batches) and the sales channel (requests) | Member 3 |
| CI/CD | `.github/workflows/ci.yml` | Lint, tests, gates, image build, smoke test, publish | Member 3 |

## 3. Data architecture

### 3.1 Entry points

| Entry point | Pattern | Data | Validated by |
|---|---|---|---|
| Batch | File drop into `data/inbox/` | Kaggle tables, standing in for extracts from core banking and the Credit Bureau | Structural contract (ingest), then Pandera (ETL) |
| Online | `POST /predict`, `/predict/batch`, `/explain` | One application per record | Pydantic schema |

Both validators are generated from the same column definitions in `config.yaml`. `TODO(decide)`: keep them in `config.yaml`, or move them to ODCS contract files (§11).

### 3.2 Ingest: file-drop protocol

The sender delivers three files per batch, **in this order**:

| File | Content | Purpose |
|---|---|---|
| `<batch_id>.zip` | The CSV tables | Payload |
| `<batch_id>.sha256` | Zip checksum and **row count per table**, as declared by the sender | Integrity and reconciliation |
| `<batch_id>.ready` | Empty | Marks the batch as complete, so a half-copied file is never read |

```mermaid
sequenceDiagram
    participant U as Upstream (simulator)
    participant I as data/inbox
    participant G as Ingest job
    participant A as archive / interim
    participant R as rejected
    U->>I: batch.zip, batch.sha256, batch.ready
    G->>I: scan for *.ready
    G->>G: verify sha256 (skip if content hash already ingested)
    G->>G: zip CRC check, expected tables present
    G->>G: structural contract: columns, keys, row counts vs declared
    alt pass
        G->>A: move zip to archive, stream CSV to typed Parquet
        G->>G: write manifest (status ACCEPTED, hashes, rows, timings)
    else fail
        G->>R: move zip to rejected, write report.json (reasons)
        G->>G: log ERROR, increment rejected-batch counter
    end
```

**Structural contract.** Defined per table in `config.yaml`: file name, primary key, foreign key, required columns and minimum rows.

| Check | On failure |
|---|---|
| Expected file is present | Reject |
| Required columns are present | Reject, listing the missing columns |
| Primary key is unique | Reject |
| Row count matches the sender's declaration (and the configured minimum) | Reject |
| `TARGET ∈ {0, 1}` | Reject |
| Foreign keys resolve to a known application | Warn, and record the count in the manifest |

Value-level rules (ranges, sentinels, categories) belong to the ETL and are **not** checked here.

`TODO(decide)`: how the rejected-batch counter reaches Prometheus. Options: a Pushgateway (one more container), or a counter exposed by a long-running ingest service.

### 3.3 Storage layout

| Path | Format | Content | Mutability |
|---|---|---|---|
| `data/inbox/` | zip + sidecars | Batches waiting to be ingested | Emptied by ingest |
| `data/archive/` | zip | Accepted batches, exactly as delivered | **Immutable** |
| `data/rejected/` | zip + `report.json` | Rejected batches with the reasons | Kept for the sender |
| `data/interim/<table>/batch_id=…/` | Parquet | Typed copy of each table, values unchanged | Append-only per batch |
| `data/processed/` | Parquet | `train.parquet`, `history_features.parquet` | Rebuilt by the ETL |
| `data/manifests/<batch_id>.json` | JSON | Lineage: hashes, row counts, status, timings | Append-only |

All paths come from config (`*_uri`), so `file://` can later become `r2://` without code changes (§9, §11). Nothing under `data/` is committed to Git.

### 3.4 ETL

Two branches, split by grain and by when they run:

| | Branch 1: credit history | Branch 2: application |
|---|---|---|
| Input | `bureau`, `previous_application` (many rows per applicant) | `application_*` (one row per application) |
| Operation | Aggregate to one row per `SK_ID_CURR` | Clean and derive row-level features |
| Runs | Offline, once per ingested batch | At training time **and** on every API request |
| Output | `history_features.parquet` | A pure function shared by training and the API |

**Branch 1 features** (about 15): loan counts, active loans, debt ratio, overdue amount and days, bad-debt count, days since the last credit (bureau); application count, refusal ratio, recent refusals, credit-to-requested ratio, days since the last decision (previous applications); and the `has_bureau` / `has_prev` flags for thin-file applicants. `TODO`: final list after EDA.

**Branch 2 features:** the `DAYS_EMPLOYED = 365243` sentinel becomes NaN plus a flag; age and years employed are derived from `DAYS_*`; ratios credit/income, annuity/income, credit/annuity (term) and goods/credit; and `ext_source_mean`.

**Leakage rules**

| Rule | Reason |
|---|---|
| The ETL fits nothing. Imputation, scaling and encoding live in the sklearn `Pipeline`, fitted on the training split only | Statistics from the test split must not reach training |
| Use only history rows with `DAYS_* < 0` | Only information available before the application date |
| Never aggregate `TARGET` | Target leakage |
| `CODE_GENDER` and age are kept for auditing and never used as model inputs | FR-5 |

### 3.5 Data contracts by layer

| Layer | Tool | Checks | On failure |
|---|---|---|---|
| Ingest | Custom checks driven by config | Files, columns, keys, row counts | Batch rejected |
| ETL (silver) | Pandera | Types, ranges, categories, nullability, positive rate | Pipeline stops before training |
| API | Pydantic | Types, ranges, required fields | HTTP 422 naming the bad field |

### 3.6 Lineage and versioning

`model_version` → MLflow run → (`batch_id`, zip SHA-256, `train.parquet` hash, git commit, config) → archived zip. Every hop is recorded automatically (NFR-3, user story 5).

## 4. ML pipeline

```mermaid
sequenceDiagram
    participant T as trainer
    participant P as data/processed
    participant M as MLflow
    participant B as models/ (bundle)
    T->>P: read train.parquet (+ manifest ids)
    T->>T: stratified 64/16/20 split (seed 42)
    T->>T: fit Pipeline(preprocess + model) on train
    T->>T: threshold minimising 5·FN + 1·FP on validation
    T->>T: metrics, fairness audit, SHAP on test
    T->>T: gates: ROC-AUC, cost, recall, fairness
    alt all gates pass
        T->>B: model.joblib, metadata.json, history_features.parquet
        T->>M: params, metrics, reports, lineage, register version N
    else any gate fails
        T->>M: log run tagged gate_failed (no bundle written)
    end
```

* Candidate models: `TODO` (logistic regression as the interpretable baseline, plus gradient boosting). The choice is made by validation ROC-AUC and business cost, then confirmed on the test set.
* Gates (thresholds in `config.yaml`, values from Part A §4): ROC-AUC ≥ 0.75, cost ≥ 15 % below approve-all, recall ≥ 0.30, gender DPD ≤ 0.10, age DPD ≤ 0.20.
* **Change from the current code:** a gate failure now blocks writing the bundle, not only the CI job (closes the gap where a failing model could be hot-reloaded).

## 5. Serving

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant H as history_features (in memory)
    participant P as Prometheus
    C->>A: POST /predict {SK_ID_CURR, application fields}
    A->>A: Pydantic validation (422 on bad input)
    A->>A: branch-2 features (shared function)
    A->>H: lookup SK_ID_CURR
    H-->>A: history row, or none (thin-file: NaN + has_bureau = 0)
    A->>A: pipeline.predict_proba → decision vs threshold
    A->>A: update counters, histograms, drift window
    A-->>C: {probability, decision, risk_level, model_version}
    P->>A: GET /metrics every 15 s
```

| Endpoint | Purpose | Use case |
|---|---|---|
| `POST /predict` | Score one application | UC-01 |
| `POST /predict/batch` | Score up to 100 applications | UC-03 |
| `POST /explain` | Score plus top-k SHAP reasons | UC-02 |
| `GET /health`, `GET /model/info` | Liveness, served version and metrics | UC-06 |
| `POST /model/reload` | Hot-reload a new bundle (admin token) | UC-06 |
| `GET /metrics` | Prometheus exposition | UC-04 |

**Model bundle** = `model.joblib` + `metadata.json` (threshold, metrics, reference statistics for drift, lineage) + `history_features.parquet`. History features ship **with** the model, so a model always serves with the feature version it was trained on, and serving does not depend on the ETL being available.

`TODO(measure)`: memory use of `history_features` in the API (estimate about 40 MB; container limit 1 GB). `TODO(decide)`: the request fields (about 20 application fields); see `api/schemas.py`.

## 6. Monitoring and alerting

| Level | Metrics | Alert rules |
|---|---|---|
| System | Up/down, latency histogram, 5xx rate, model loaded | `CreditAPIDown`, `CreditAPIHighErrorRate`, `CreditAPIHighLatencyP95` (> 500 ms), `CreditModelNotLoaded` |
| Model | Score distribution, per-feature drift (rolling mean vs training) | `CreditFeatureDrift` (> 1 training std for 5 min), `CreditPredictionDistributionShift` |
| Business | Approve and reject counts | `CreditApprovalRateOutOfBand` (outside 70–95 %, replaces the "> 80 % rejected" rule) |
| Data | Ingest batches by status | `CreditIngestBatchRejected` (`TODO`: depends on the §3.2 decision) |

* Drift demo: `scripts/simulate_traffic.py` replays `application_test` normally or with shifted features.
* `TODO`: configure a real Alertmanager receiver (Discord or Slack webhook) for the live demo.
* `TODO`: dashboard panels for the new business band and the ingest status.

## 7. CI/CD

```mermaid
flowchart LR
    A[push / PR] --> L[lint<br/>ruff] --> T[tests<br/>unit · data · integration · model] --> G[pipeline on synthetic zip<br/>ingest → ETL → train → gates] --> D[docker build<br/>+ smoke test] --> P[publish image<br/>main only]
```

* CI never sees the real data (licence, 2.6 GB). It runs the **same code path** on a synthetic zip with the real schema, generated by `synthetic.py`.
* The real-data gate runs where the data exists: locally (`make pipeline`) and, optionally, on a self-hosted runner. `TODO(decide)`.
* Release stays manual: CI publishes an image; a person deploys it and reloads the model (principle 4).

## 8. Technology choices

| Need | Choice | Why | Alternatives considered |
|---|---|---|---|
| Batch ingest | Custom Python (pyarrow streaming CSV → Parquet) | Small surface, every principle visible in code, bounded memory | Airbyte, Meltano, dlt (built for many SaaS or database sources; overkill for one file feed) |
| Storage format | Parquet | Columnar, typed, about 5× smaller and about 10× faster to read than CSV | CSV (no types), Delta or Iceberg (no need for ACID here) |
| Data validation | Pandera + Pydantic | Pandera for DataFrames in ETL and tests, Pydantic for API requests | Great Expectations (heavier setup) |
| Feature lookup | Parquet loaded into API memory | About 356k rows, sub-millisecond lookup, no extra service | Redis, Feast (§11) |
| Model | `TODO` | `TODO` after model comparison | Logistic regression, gradient boosting, random forest |
| Tracking | MLflow | Tracking plus registry in one container | W&B (SaaS), DVC (no UI) |
| Serving | FastAPI | Typed validation, automatic OpenAPI, easy Prometheus integration | Flask, BentoML, MLflow serving |
| Packaging | Docker Compose | Meets the brief, one command (NFR-4) | Kubernetes (overkill for one model) |
| Monitoring | Prometheus + Grafana + Alertmanager | Open-source standard, dashboards as code | ELK, Evidently |
| Fairness / explainability | Fairlearn + SHAP | Clear group metrics; exact TreeSHAP | AIF360, LIME |

## 9. Scalability

Scalability is analysed along three independent dimensions.

### 9.1 Data in (ingest and ETL)

The ingest **core** (dedupe, contract, quarantine, convert, manifest) stays the same at every stage. Only the transport and the trigger change.

| Stage | Transport | Trigger | Compute | Freshness | Status |
|---|---|---|---|---|---|
| **0** | Copy into `data/inbox/` | `make ingest` | pyarrow streaming, single process | Daily | **Implemented** |
| **1** | Object storage `landing/` (R2 or S3) | Schedule, or bucket event → queue → worker | Same, or DuckDB | Minutes to hours | Extension (§11) |
| **2** | CDC (Debezium) → Kafka → sink writing Parquet into `landing/` | Each completed sink file | DuckDB or Polars, parallel workers | Minutes | Design only |
| **3** | Kafka | Continuous | Flink or Spark Structured Streaming + online feature store | Seconds | Design only |

| Trigger to move on | Next stage |
|---|---|
| Several source systems, durable shared storage, several readers | 1 |
| Ingest exceeds its batch window, or files exceed one machine's memory | 2 |
| Business needs features fresher than one day | 2 |
| Features needed within seconds (e.g. fraud at the point of sale) | 3 |

Credit scoring of loan applications needs **stage 1–2 at most**: credit history changes daily, not by the second.

**What makes stage 0 ready to scale:** bounded memory (CSV streamed in blocks, Parquet written in row groups); content-hash idempotency, which is required before any at-least-once queue; stateless per-table processing; configurable URIs; and batch-partitioned outputs.

`TODO(measure)`: rows/s, peak RAM and duration per table for v1, recorded in the manifest, and the resulting capacity of one machine per night.

### 9.2 Training

Single machine, CPU. `TODO(measure)`: fit time on the full training set. Beyond one machine: columnar engines for feature building, then distributed training (out of scope).

### 9.3 Serving

Stateless API, one Uvicorn worker per container (keeps Prometheus counters correct without multiprocess mode). Scale out by adding replicas behind a load balancer. `TODO(measure)`: p50 and p95 latency, and requests/s per replica, with the Home Credit model.

## 10. Trade-offs

| Dimension | Decision | Trade-off |
|---|---|---|
| **Complexity vs realism** | File drop and a local folder, not Kafka or a cloud lake | Easy to run and demo; the path to the realistic version is designed in §9 |
| **Cost** | Open source only, one VM or laptop | No managed services, so backups, authentication and TLS are ours to operate |
| **Freshness vs simplicity** | Daily batch for history features | Good enough for loan applications; stale for use cases that need same-day behaviour |
| **Feature lookup in the API vs sent by the client** | API looks up history by `SK_ID_CURR` | Realistic (lenders query the bureau themselves) and fewer fields in each request; the API now holds state that must ship with the model |
| **Latency vs explainability** | SHAP only on `/explain` | `/predict` stays fast; explanations cost extra milliseconds on request |
| **Accuracy vs fairness** | Protected attributes excluded and fairness gates enforced | Possible small AUC cost; proxies can still carry bias (see Part E) |
| **Automation vs oversight** | Alerts are automatic; retraining and release are manual | Slower reaction, but auditable, as required for a high-risk system |
| **Data in CI** | Synthetic data with the real schema | CI is fast and licence-safe, but cannot catch problems that only show up on real data, so the real-data gate runs elsewhere |

## 11. Future extensions

| Extension | What it adds | Notes |
|---|---|---|
| **Data lake on Cloudflare R2** | Stage 1 of §9.1: `landing/bronze/silver/gold` on S3-compatible storage, also the MLflow artifact store | Same code, URIs change from `file://` to `r2://`. Free tier covers the data size |
| **Warehouse on DuckDB** | SQL over the lake: `fact_application`, `dim_applicant`, `fact_prediction`, marts for EDA and fairness reporting | Embedded; no extra service |
| **Inference logging + delayed labels** | Join logged predictions with labels when they arrive to measure live performance | Closes the feedback loop |
| **ODCS data contracts** | Contracts as standard YAML (Bitol ODCS) that generate the Pandera and Pydantic schemas | One definition for both entry points |
| **Feast feature store** | Offline and online stores, point-in-time joins | Feast has an official credit-scoring tutorial |
| **CDC / streaming** | Stages 2–3 of §9.1 | Industry pattern: Debezium → Kafka → lakehouse bronze |

**Industry reference.** `TODO`: one paragraph on how Vietnamese banks do this (for example Techcombank: a data lake fed by 50+ systems, Kafka on Amazon MSK, Kappa streaming, a Databricks lakehouse; VPBank with AWS and Databricks), with sources, to position this design as a scaled-down version of the same pattern.

## Open decisions

| # | Decision | Section |
|---|---|---|
| 1 | Ingest and ETL in `trainer`, or in a separate `pipeline` service | §1 |
| 2 | Contracts in `config.yaml`, or ODCS files | §3.1 |
| 3 | How the rejected-batch metric reaches Prometheus (Pushgateway or a long-running service) | §3.2, §6 |
| 4 | Final model family | §4, §8 |
| 5 | API request fields | §5 |
| 6 | Real-data gate: local only, or a self-hosted runner | §7 |
