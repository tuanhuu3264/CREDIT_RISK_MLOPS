# E. Responsible AI

Credit scoring decides who gets access to money. It is classified as **high-risk** under the EU AI Act (Annex III). This document covers fairness, explainability, privacy and ethics, and points to the code that enforces each one.

## 1. Fairness analysis

### Protected attributes

| Attribute | Source | Used by model? |
|---|---|---|
| Sex | derived from `personal_status` | **No**, audit only |
| Marital status | `personal_status` | **No** |
| Foreign worker | `foreign_worker` | **No** |
| Age | `age` | Yes (legitimate risk factor, justified below), and audited as `<25` vs `≥25` |

Exclusion is configured in `configs/config.yaml → features.excluded_from_model`. It is **tested**: `test_invariance_to_protected_attributes` changes only sex or foreign-worker status and asserts the score is identical.

### Metrics

The favourable outcome is **approval**. For each group we report (in `responsible_ai/fairness.py`):

* **Approval rate.** Its max gap is the *demographic parity difference* (DPD).
* **TPR and FPR on defaulters.** The larger of the two gaps is the *equalized odds difference* (EOD).

### Results (random forest, real data, test set n = 200)

| Group | n | Approval rate | TPR (defaulters caught) | FPR (good clients rejected) |
|---|---|---|---|---|
| female | 61 | 0.33 | 0.85 | 0.59 |
| male | 139 | 0.35 | 0.88 | 0.57 |
| age < 25 | 39 | 0.21 | 0.89 | 0.70 |
| age ≥ 25 | 161 | 0.37 | 0.85 | 0.55 |

(Full numbers are regenerated on every training run in `reports/fairness_report.json` and logged to MLflow.)

| Feature | DPD | EOD | Gate (DPD / EOD) | Result |
|---|---|---|---|---|
| sex | **0.02** | **0.03** | 0.10 / 0.20 | ✅ pass |
| age_group | **0.17** | **0.15** | 0.30 / 0.35 | ✅ pass |

### Findings

We trained each of the 3 model types on 4 different random splits (seeds 42, 7, 1, 2024), with and without the age features. Values are averages over the 4 splits:

| Model | Age features | ROC-AUC | Cost | DPD sex | DPD age | EOD age |
|---|---|---|---|---|---|---|
| Random forest | kept | **0.817** | **0.506** | 0.03 | 0.20 | 0.20 |
| XGBoost | kept | 0.791 | 0.571 | 0.03 | 0.17 | 0.19 |
| Logistic regression | kept | 0.799 | 0.547 | 0.04 | 0.11 | 0.14 |
| Random forest | dropped | 0.823 | 0.579 | 0.05 | 0.11 | 0.14 |
| XGBoost | dropped | 0.797 | 0.536 | 0.06 | 0.11 | 0.12 |
| Logistic regression | dropped | 0.797 | 0.551 | 0.07 | 0.08 | 0.12 |

1. **No meaningful sex disparity** for any model (average DPD ≤ 0.07).
2. **Young applicants are approved less often.** This partly reflects a real difference in base rates: under-25s default more often in the training data. But a gap of this size has to be justified and monitored.
3. **Dropping age reduces the age gap but does not remove it.** Without `age` and `credit_to_age`, the random forest's age DPD falls from 0.20 to 0.11. It does not reach zero, because other features act as proxies for age (employment length, housing, residence duration). Dropping age also **raises business cost by 14%** (0.506 → 0.579). This is the accuracy–fairness trade-off, and it has to be decided by people, not by the algorithm. *Team decision: keep age (it is a legitimate, legally permitted risk factor), but gate and monitor the gap.*
4. **Fairness estimates are noisy on 200 test rows.** Each model breached a gate on exactly one of the four splits, each time only marginally: RF age EOD 0.378 vs 0.35, XGBoost 0.352, logistic regression sex DPD 0.105 vs 0.10. CI uses a fixed seed (42) so the gate is reproducible. A better gate would use bootstrap confidence intervals or repeated cross-validation (see future work).
5. An earlier 3-group age split (`<25 / 25–60 / >60`) was unusable. The `>60` group had about 13 test rows, and the same model's age DPD swung from 0.23 to 0.63 between splits. We switched to the `<25` vs `≥25` split used in the German Credit fairness literature (Kamiran & Calders, 2009).

### Why the gates are what they are

* **Sex: strict (0.10).** There is no legitimate reason for a difference.
* **Age: looser (0.30 / 0.35).** Many credit regulations allow age as a risk factor when it is statistically justified. The `<25` test group is small (~35), so the estimates are noisy (±0.1 between splits).
* The gates live in `config.yaml` and run in `tests/model/test_model_validation.py`. **A model that fails them cannot pass CI.**

### Mitigation options (future work)

* Bootstrap confidence intervals for DPD and EOD, gating on the upper bound rather than the point estimate.

* Post-processing with `fairlearn.postprocessing.ThresholdOptimizer`: per-group thresholds under a DPD constraint. This raises legal questions, because explicit group-specific treatment may itself be prohibited.
* In-processing with `ExponentiatedGradient` under a demographic-parity constraint.
* Human review of all rejections for applicants under 25.

## 2. Explainability

| Level | How | Where |
|---|---|---|
| Global | Mean \|SHAP\| per original feature (one-hot columns aggregated back) | `reports/shap_importance.png`, MLflow artifacts, `/model/info → top_features` |
| Local | Top-k SHAP reasons for each applicant | `POST /explain` |

Top global drivers: **checking account status**, **credit history**, **loan duration**, **savings** and **other payment plans**. These match domain intuition, which is a sanity check that the model learned sensible patterns. A directional behaviour test (`test_directional_checking_account`) asserts that a negative checking balance increases risk.

`/explain` is designed to back an **adverse action notice** ("your application was declined mainly because of: …"). The EU GDPR (Art. 22) and the AI Act require this kind of explanation for automated decisions.

## 3. Data privacy

| Risk | Control |
|---|---|
| Personal data in logs | The API logs only the model version, decision and errors. Request bodies are not logged. |
| Personal data in metrics | Prometheus holds only aggregates (counters, histograms, mean shifts), never individual records. |
| Sensitive attributes | Sex, marital status and nationality are optional in the API and never reach the model. In production they should be stored separately, with restricted access, purely for auditing. |
| Data at rest | The dataset is downloaded at runtime and git-ignored. MLflow stores only a 5-row input example. |
| Secrets | `ADMIN_TOKEN` and the Grafana password come from `.env` (git-ignored). |
| Data minimisation | Only the 18 fields needed for scoring are required. No name, ID number or address. |
| Retention | In production, requests would be retained only as long as credit regulation requires, under Vietnam's Decree 13/2023 and the GDPR. |

The German Credit dataset is public and anonymised. With a real bank's data we would also need a DPIA, consent or legitimate-interest basis, and pseudonymisation.

## 4. Ethical implications

* **Human in the loop.** The model *recommends*. Rejections and borderline cases (`risk_level = medium`) go to a credit officer, which avoids fully automated adverse decisions.
* **Historical bias.** The labels come from past lending decisions in 1994 Germany. If past officers were biased, the model learns that bias. Fairness audits catch some of this, but not all.
* **Feedback loops.** Rejected applicants never get a loan, so we never observe whether they would have repaid. Retraining only on approved loans can reinforce past decisions. Reject inference or a small randomised approval budget are known remedies.
* **Asymmetric harm.** A false rejection can push someone towards predatory lenders. The 5:1 cost matrix is the bank's view of cost, not the applicant's.
* **Accountability.** Every prediction returns `model_version`. Every model in MLflow has its data source, metrics and fairness gaps logged, and CI publishes the fairness table in the job summary.
* **Drift.** A model trained on one population and applied to another can be both inaccurate and unfair. The `CreditFeatureDrift` alert prompts a review.
* **Limitations.** The dataset is small and dated. These results show the *process*, and the numbers should not be read as a production-ready credit policy.
