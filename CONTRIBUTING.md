# Contributing & Team Roles

## Team

> TODO: replace with real names, student IDs and GitHub handles.

| Member | Role | Owns (code) | Owns (rubric) |
|---|---|---|---|
| Member 1 | **ML Engineer**: data, features, training | `src/credit_risk/data`, `features`, `models`, MLflow | C (ML pipeline), A |
| Member 2 | **Backend / Serving Engineer** | `src/credit_risk/api`, `Dockerfile`, `docker-compose.yml` | C (deployment), F (API docs, user guide) |
| Member 3 | **MLOps Engineer**: monitoring, CI/CD | `monitoring/`, `.github/workflows/`, `scripts/` | C (monitoring), D (CI/CD) |
| Member 4 | **QA & Responsible AI** | `tests/`, `src/credit_risk/responsible_ai`, `docs/responsible_ai.md` | D (tests), E, B (architecture review) |

Everyone reviews at least one PR from each other member, so every person has commits *and* reviews across the codebase. Every member presents one part of the live demo:

| Demo segment | Presenter |
|---|---|
| Problem, architecture | Member 1 |
| Training + MLflow + registry | Member 1 |
| API, Swagger, `/explain` | Member 2 |
| Grafana, drift and alert firing live | Member 3 |
| CI pipeline run, fairness gate | Member 4 |

## Workflow

### Branching (GitHub Flow + `develop`)

```
main        ← protected, release only (tagged v0.x), auto-publishes Docker image
 └ develop  ← integration branch, CI must be green
    ├ feat/<short-name>     new feature        e.g. feat/shap-endpoint
    ├ fix/<short-name>      bug fix
    ├ test/<short-name>     tests only
    └ docs/<short-name>     docs only
```

1. Create an issue and assign yourself.
2. `git checkout develop && git pull && git checkout -b feat/<name>`.
3. Commit small and often (see below).
4. `make lint test` locally.
5. Open a PR into `develop` and fill in the template. At least **1 approval** is required, and CI must be green.
6. Squash-merge. Once a week (and before the presentation), `develop` is merged into `main` and tagged.

### Commit messages ([Conventional Commits](https://www.conventionalcommits.org/))

```
feat(api): add /explain endpoint with SHAP top-k reasons
fix(features): handle zero duration in monthly_payment
test(model): add invariance test for personal_status
ci: cache pip dependencies
docs(rai): document age proxy experiment
```

### Code standards

* `ruff check` and `ruff format` pass (CI enforces this).
* New logic needs a test, in the right folder and with the right marker:

| Folder | Marker | What |
|---|---|---|
| `tests/unit` | `unit` | pure functions, no I/O |
| `tests/data` | `data` | data contract / quality |
| `tests/model` | `model` | performance, fairness and behavioural gates |
| `tests/integration` | `integration` | API through HTTP |

* Config values go in `configs/config.yaml`, not hard-coded.
* Never commit data, models, `mlflow.db` or `.env` (see `.gitignore`).

### Definition of done

- [ ] Code + tests + docs updated
- [ ] CI green (lint, tests, model gate, docker smoke test)
- [ ] Reviewed and approved by one teammate
- [ ] If model behaviour changed: MLflow run linked in the PR, fairness table checked
