# A. Problem Definition & Requirements

## 1. Business context

Home Credit is a consumer-finance lender. It serves people with **little or no credit history** ("thin-file" or unbanked customers), the group that traditional banks usually turn away. It offers cash loans and revolving loans (credit lines), sold through retail partners and online.

For this kind of lender, credit decisions are hard for three reasons:

* **Little history to rely on.** 14% of applicants have no record at the Credit Bureau. Their default rate is 10.1%, compared with 7.7% for applicants who have a record. A rule such as "reject if no bureau history" would turn away exactly the customers the business exists to serve.
* **Volume and speed.** Point-of-sale loans need a decision while the customer is still at the counter. Manual review of every application does not scale, and two officers can decide the same file differently.
* **Asymmetric cost.** Approving an applicant who then defaults loses a large part of the loan. Rejecting a good applicant only loses the margin on that loan (see §5.1).

**Problem statement.** *Given a loan application and the applicant's credit history (Credit Bureau records and previous Home Credit applications), estimate the probability that the applicant will have payment difficulties. Turn that probability into an approve / reject recommendation that minimises the expected credit loss. Every recommendation must come with its main reasons, and the model must not treat applicants differently because of gender or age beyond what their risk justifies.*

The model **supports** the credit officer and does not replace them. Clear approvals can be fast-tracked. Rejections and borderline cases go to a human, who makes the final decision (see [responsible_ai.md](responsible_ai.md)).

## 2. Data

**Source:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle, 2018). It consists of 7 tables, about 2.6 GB of CSV in total, joined on the applicant key `SK_ID_CURR`.

| Table | Rows | Grain | Use in this project |
|---|---|---|---|
| `application_train` | 307,511 | 1 row per application, 122 columns, has `TARGET` | **Main table**: training and evaluation |
| `application_test` | 48,744 | Same columns, **no label** | Replayed as simulated "live" traffic for monitoring and drift demos |
| `bureau` | 1,716,428 | 1 row per loan at other lenders | Aggregated per applicant (v1) |
| `previous_application` | 1,670,214 | 1 row per earlier Home Credit application | Aggregated per applicant (v1) |
| `bureau_balance` | 27,299,925 | Monthly status of bureau loans | Stretch goal |
| `installments_payments` | 13,605,401 | Each repayment on earlier Home Credit loans | Stretch goal |
| `POS_CASH_balance`, `credit_card_balance` | 10.0 M, 3.8 M | Monthly snapshots of earlier Home Credit loans | Stretch goal |

**Label.** `TARGET = 1` means the client had *payment difficulties*: a payment more than X days late on at least one of the first Y instalments. Kaggle does not disclose X and Y. `TARGET = 0` covers every other case. Throughout this project, "default" means `TARGET = 1`.

**What makes this data hard** (measured on `application_train`):

| Challenge | Fact | Consequence |
|---|---|---|
| Class imbalance | **8.07 %** positives (24,825 of 307,511) | Accuracy is meaningless. We use ROC-AUC, PR-AUC and business cost, and set the decision threshold from cost rather than at 0.5. |
| Missing values | 67 of 122 columns have gaps, and 41 are more than 50 % empty. `EXT_SOURCE_1` is 56 % missing. | Imputation inside the model pipeline, plus "is missing" treated as information. |
| Sentinel values | `DAYS_EMPLOYED = 365243` (about 1,000 years) in 55,374 rows (18 %), mostly pensioners | Mapped to missing, with a separate flag. |
| One-to-many tables | Bureau and previous applications have many rows per applicant | Aggregated offline into one feature row per applicant. |
| Sensitive attributes | `CODE_GENDER` (66 % F, 34 % M, 4 rows `XNA`); age derived from `DAYS_BIRTH` (20 to 69 years) | Excluded from model inputs and kept for the fairness audit only. Note that default rates differ by group: 10.1 % for M vs 7.0 % for F, and 12.3 % for under-25 vs 5.2 % for over-55. |

## 3. Users and use cases

| Actor | Goal |
|---|---|
| **Sales channel** (point-of-sale terminal, online app) | Gets a decision in real time while the customer waits |
| **Credit officer** | Reviews referred cases and explains the decision to the customer |
| **Applicant** | Receives a decision and, if rejected, the main reasons |
| **Risk manager** | Watches approval rate and population drift, and decides when to retrain or change the threshold |
| **ML / MLOps engineer** | Trains and compares models, releases a new version, and responds to alerts |
| **Compliance / auditor** | Checks fairness before each release and audits individual decisions |

### Use cases

| ID | Use case | Actor | Main flow | Endpoint / tool |
|---|---|---|---|---|
| UC-01 | Score one application | Sales channel | Send the application and receive the default probability, a decision (`approve` / `reject`) and a risk level (`low` / `medium` / `high`) | `POST /predict` |
| UC-02 | Explain a decision | Credit officer, applicant | Receive the prediction plus the top-k features that pushed the score up or down | `POST /explain` |
| UC-03 | Score a batch | Risk manager | Re-score up to 100 applications in one call, for example a portfolio review | `POST /predict/batch` |
| UC-04 | Monitor the live population | Risk manager | Dashboard of approval rate, score distribution and per-feature drift; alert when they move | Grafana, Alertmanager |
| UC-05 | Train and compare models | ML engineer | Run the pipeline, compare runs and register a new version | MLflow |
| UC-06 | Release a model | ML engineer | A model reaches serving only if it passes the performance and fairness gates; then hot-reload it without downtime | CI gate, `POST /model/reload` |
| UC-07 | Audit fairness | Compliance | Read the per-group report (approval rate, TPR, FPR by gender and age) attached to every training run | `reports/fairness_report.json`, MLflow |

### User stories and acceptance criteria

1. *As a sales channel, I want a decision in under half a second, so the customer is not kept waiting.*
   Accepted when p95 latency of `/predict` is under 500 ms under the demo load.
2. *As a credit officer, I want the three to five main reasons behind every score, so I can explain a rejection in plain words.*
   Accepted when `/explain` returns `top_reasons` with feature, value, contribution and direction for every request.
3. *As a risk manager, I want to be alerted when the incoming population differs from the training data, so we do not keep scoring with a stale model.*
   Accepted when replaying shifted traffic fires `CreditFeatureDrift` within 10 minutes.
4. *As compliance, I want proof before each release that the approval-rate gap between men and women stays within the agreed limit.*
   Accepted when CI fails for any model whose gender demographic-parity difference is above 0.10.
5. *As an ML engineer, I want every training run to be reproducible and traceable, so I can tell exactly which data, code and parameters produced the model in production.*
   Accepted when every served `model_version` maps to one MLflow run with its parameters, metrics and artifacts.

### Requirements

| ID | Type | Requirement |
|---|---|---|
| FR-1 | Functional | Return a default probability, a decision and a risk level for a valid application |
| FR-2 | Functional | Reject invalid input with HTTP 422 and a message naming the bad field |
| FR-3 | Functional | Explain any single prediction with feature-level contributions |
| FR-4 | Functional | Report the served model version and its metrics, and reload a new model without restarting |
| FR-5 | Functional | Never use gender or age as model inputs, but accept them for auditing |
| NFR-1 | Performance | p95 latency under 500 ms for `/predict` |
| NFR-2 | Availability | Alert within 1 minute if the API is down or serving without a model |
| NFR-3 | Reproducibility | Same data, config and seed produce the same model and metrics |
| NFR-4 | Portability | The whole stack starts with one `docker compose up` command |
| NFR-5 | Quality | No model reaches serving without passing data, performance and fairness gates in CI |

## 4. Success metrics

Metrics are defined at three levels, and each one is enforced somewhere: in a CI gate, an alert or a dashboard. The **baseline** column comes from a first experiment: gradient boosting on `application_train` only, without credit-history features, on a stratified 64 / 16 / 20 split with seed 42 and a 5 : 1 cost ratio. The pipeline's results replace these numbers once it is built.

| Level | Metric | Target | Enforced by | Baseline |
|---|---|---|---|---|
| **Business** | Expected cost per applicant, (5·FN + 1·FP) / N | **≥ 15 % below** the approve-everyone policy (0.404) | CI gate | 0.340 (−16 %) |
| | Defaulters caught (recall on `TARGET = 1`) | ≥ 0.30 | CI gate | 0.36 |
| | Approval rate | Between 70 % and 95 %; alert if the live rate leaves this band | Alert + dashboard | 89 % |
| **Model** | ROC-AUC (test) | **≥ 0.75** (gate); stretch goal 0.77 with credit-history features | CI gate | 0.755 |
| | PR-AUC, Brier score | Reported and tracked across runs (no fixed gate) | MLflow | n/a |
| | Demographic parity difference, gender | **≤ 0.10** | CI gate | 0.06 |
| | Demographic parity difference, age < 25 vs ≥ 25 | **≤ 0.20** (age is a legitimate risk factor, see E) | CI gate | 0.17 |
| | Feature drift, live vs training mean | Alert above 1 training standard deviation, sustained 5 min | Alert | n/a |
| **System** | p95 latency `/predict` | < 500 ms | Alert | to be measured |
| | Availability | ≥ 99 %; alert after 1 min down | Alert | to be measured |
| | 5xx error rate | < 5 % | Alert | to be measured |

ROC-AUC is the headline model metric because it does not depend on the threshold and is the standard way to compare credit scorecards. It is also the Kaggle competition metric. Business cost is the metric that sets the threshold.

## 5. Scope, constraints and assumptions

### 5.1 Key business assumption: the cost of a wrong decision

The dataset publishes no cost matrix, so we set one and keep it in `configs/config.yaml`.

* **Approving a defaulter (false negative)** loses roughly the unrecovered part of the loan. We assume a loss-given-default of about 50 % of the credit amount.
* **Rejecting a good client (false positive)** loses the net margin on the loan. We assume about 10 % of the credit amount.

That gives a ratio of about **5 : 1**, which we use as the default. Because this choice drives the threshold and everything that follows from it, we report how the results change for other ratios (baseline model, test set):

| FN : FP | Threshold | Cost reduction vs approve-all | Defaulters caught | Approval rate | DPD gender | DPD age < 25 |
|---|---|---|---|---|---|---|
| 3 : 1 | 0.28 | 6 % | 15 % | 97 % | 0.02 | 0.05 |
| **5 : 1** | **0.17** | **16 %** | **36 %** | **89 %** | **0.06** | **0.17** |
| 10 : 1 | 0.08 | 33 % | 67 % | 67 % | 0.11 | 0.31 |

The ratio is a **business decision, not a modelling one**. A more risk-averse lender catches more defaulters, but approves fewer people and widens the gaps between groups. Changing it only requires editing the config and retraining.

### 5.2 In scope

* A binary default model trained on `application_train`, plus features aggregated from `bureau` and `previous_application`.
* A REST API (FastAPI) for single and batch scoring, with SHAP explanations.
* Experiment tracking and a model registry (MLflow).
* Docker Compose deployment of the API, MLflow, Prometheus, Alertmanager and Grafana.
* Monitoring at the system, model and business levels, with alerting rules.
* Data-quality, performance and fairness gates in GitHub Actions.
* `application_test`, which has no labels, replayed as simulated live traffic.

### 5.3 Out of scope

* Loan pricing, credit limits and amount recommendations.
* A user interface for officers (Swagger UI serves as the demo UI).
* Authentication beyond an admin token for `/model/reload`.
* Automatic retraining and automatic deployment. An alert tells a human, and the human decides whether to retrain and release, as required for a high-risk system (§5.4).
* Integration with a real core-banking or Credit Bureau system. Credit-history features are precomputed from the dataset.
* The remaining four history tables (`bureau_balance`, `installments_payments`, `POS_CASH_balance`, `credit_card_balance`), which are stretch goals.

### 5.4 Constraints

* **Delayed labels.** We only learn whether a loan defaulted after its first instalments are due, which can be months later. In production we therefore cannot measure accuracy live. Monitoring relies on proxies (drift, score distribution, approval rate), and the real metrics are recomputed when labels arrive.
* **Data size and licence.** The raw data is about 2.6 GB and is licensed by Kaggle for competition and research use. It is never committed to Git. CI cannot download it, so CI runs on a small synthetic dataset with the same schema, and the gate on real data runs where the data is available.
* **Regulation.** Credit scoring is a **high-risk** AI use under the EU AI Act (Annex III). That requires human oversight, transparency to applicants, logging and bias monitoring. In Vietnam, applicant data is personal data under the Law on Personal Data Protection (No. 91/2025/QH15, in force since 1 January 2026), which replaces most of Decree 13/2023/ND-CP.
* **Infrastructure.** CPU only, a single VM or laptop, open-source tools only. Training must finish in minutes; the baseline fits in under a minute.
* **Team and time.** 4 people, 4 weeks.

### 5.5 Assumptions

* The 2018 Kaggle population is representative enough to demonstrate the pipeline. **The pipeline is the deliverable:** the same code would be retrained on a lender's own, current data.
* At scoring time, the applicant's credit-history aggregates are available. In production they would come from the Credit Bureau and the lender's own systems. Here they are precomputed from the dataset.
* The 5 : 1 cost ratio (§5.1) is close enough to real economics to choose the threshold.
