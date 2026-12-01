# Exploratory Data Analysis (Home Credit)

Everything is in one notebook: [`eda_home_credit.ipynb`](eda_home_credit.ipynb). It turns the raw Kaggle tables into **decisions** (cleaning rules, feature list, API request fields, fairness setup). Each section ends with a *Findings* cell; copy the key results into the log below.

| § | Section | Feeds | Owner |
|---|---|---|---|
| 0 | Setup (helpers, load tables once) | | |
| 1 | Dataset overview | Part A §2, ingest contract | Member 1 |
| 2 | Missing values and anomalies | ETL cleaning rules, Pandera schema | Member 1 |
| 3 | Which application features predict default? (IV, AUC) | Feature shortlist, SHAP sanity check | Member 1 |
| 4 | Credit history: bureau and previous applications | ETL branch 1 (`history_features`) | Member 1 |
| 5 | Sensitive attributes and proxies | Part E, fairness gates | Member 4 |
| 6 | Feature shortlist and API request fields | `config.yaml`, `api/schemas.py` | Member 1 + 2 |

## How to run

1. The data must exist in `data/raw/` (the extracted folder, or the Kaggle zip).
2. `pip install -r requirements-dev.txt` (pandas, matplotlib, scikit-learn, ipykernel).
3. Open the notebook in VS Code (Jupyter extension) or Jupyter Lab, pick the project's Python kernel, then **Run All**. Sections depend on earlier ones (for example §6 uses the ranking from §3), so run top to bottom.

The first run reads the CSVs and caches them in `eda/.cache/` (git-ignored); later runs take under a minute. Figures go to `eda/figures/`, result tables to `eda/outputs/`. Both hold aggregates only and may be committed.

## Before you commit

The data is licensed by Kaggle (no redistribution) and contains personal attributes, so committed outputs must **never show raw rows**: no `df.head()` or `df.sample()` in saved outputs, only counts, rates, summaries and charts. If in doubt, use **Clear All Outputs** before committing. Only one person should edit the notebook at a time: notebook merge conflicts are hard to resolve by hand.

## Findings log

| § | Finding | Decision | Where it lands |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |
| 5 | | | |
| 6 | | | |
