# AutoML Platform

[![License: PolyForm Strict 1.0.0](https://img.shields.io/badge/License-PolyForm%20Strict%201.0.0-blue.svg)](./LICENSE)

A full-stack AutoML platform: upload tabular or time-series data, auto-train and
compare models across five pluggable AutoML engines, serve predictions, and
monitor drift — all from a web UI.

Upload a CSV/Excel dataset → automated EDA with pre-training bias screening →
train classification/regression models (or a forecasting model on time-series
data) with your choice of engine —
[AutoGluon](https://auto.gluon.ai/), H2O AutoML, FLAML, TPOT, or PyCaret —
→ compare them on a leaderboard (feature importance, SHAP, diagnostic plots,
forecast charts, cohort/fairness analysis) → promote a champion and serve
predictions (UI or a stable API-key endpoint that always tracks the current
champion) → A/B compare a challenger against it → export a model (AutoGluon
bundle, standalone Dockerfile, or best-effort ONNX) → schedule retraining →
monitor data/target drift.

## Screenshots

<table>
<tr>
<td width="50%"><img src="images/create-project.png" alt="Create project dialog with AutoML engine picker"/><br/><sub><b>Pick your engine</b> — AutoGluon, H2O AutoML, FLAML, TPOT, or PyCaret, each tagged with what it supports (time series, ONNX, SHAP).</sub></td>
<td width="50%"><img src="images/projects-dashboard.png" alt="Projects dashboard"/><br/><sub><b>Projects dashboard</b> — every project at a glance, with its engine, dataset, and last update.</sub></td>
</tr>
<tr>
<td width="50%"><img src="images/project-overview.png" alt="Project overview"/><br/><sub><b>Project overview</b> — dataset stats and one-click jumps into EDA, training, and the model list.</sub></td>
<td width="50%"><img src="images/eda-bias-report.png" alt="Automated EDA with bias report"/><br/><sub><b>Automated EDA</b> — missing-value checks, a pre-training bias/fairness report, and per-column profiling before you train anything.</sub></td>
</tr>
<tr>
<td width="50%"><img src="images/training-configuration.png" alt="Training configuration dialog"/><br/><sub><b>Training configuration</b> — target, metric, preset, bias-field exclusion, and raw hyperparameter overrides for power users.</sub></td>
<td width="50%"><img src="images/leaderboard.png" alt="Model leaderboard"/><br/><sub><b>Leaderboard</b> — every trained model ranked by score, with drill-ins for feature importance, SHAP, and diagnostics.</sub></td>
</tr>
<tr>
<td width="50%"><img src="images/export-model.png" alt="Export model dialog"/><br/><sub><b>Export a model</b> — native AutoGluon bundle, standalone Dockerfile + serve.py, or best-effort ONNX.</sub></td>
<td width="50%"><img src="images/predictions.png" alt="Predictions"/><br/><sub><b>Predictions</b> — instant preview predictions or full-file batch scoring against any trained model.</sub></td>
</tr>
</table>

## Docs

- [ARCHITECTURE.md](./ARCHITECTURE.md) — components, data model, request/task flows
- [USER_MANUAL.md](./USER_MANUAL.md) — API keys & the predictions API (start here for integrations)
- [USER_MANUAL_ADVANCED.md](./USER_MANUAL_ADVANCED.md) — full internal REST API reference
- [FEATURE_ROADMAP.md](./FEATURE_ROADMAP.md) — what's built vs. what's next

## Stack

| Layer | Tech |
|-------|------|
| Frontend | React 18 · TypeScript · Vite · Tailwind CSS |
| Backend | FastAPI (async) · SQLAlchemy 2 · Pydantic |
| Workers | Celery + Celery Beat (Redis broker) |
| ML | AutoGluon · H2O AutoML · FLAML · TPOT · PyCaret (pluggable engines, tabular + time series) · scikit-learn · SHAP · Evidently · ONNX |
| Data | PostgreSQL 16 · Redis 7 |
| Infra | Docker Compose · Alembic migrations |

See [ARCHITECTURE.md](./ARCHITECTURE.md) for a full breakdown.

## Quick start

Requires Docker + Docker Compose.

```bash
./start.sh    # build images and start the whole stack (detached)
./stop.sh     # stop and remove all containers
```

Then open:

- **App** — http://localhost:5173
- **API docs** — http://localhost:8000/docs
- **Health** — http://localhost:8000/api/health

The backend runs Alembic migrations automatically on startup.

## Handy commands

```bash
docker compose ps                    # service status
docker compose logs -f               # tail all logs
docker compose logs -f celery_beat   # tail one service
```

## Services & ports

| Service | Port | Role |
|---------|------|------|
| frontend | 5173 | React app (Vite dev server) |
| backend | 8000 | FastAPI REST API |
| postgres | 5432 | Database |
| redis | 6379 | Celery broker / result backend |
| celery_worker | — | Runs training, EDA, dataset processing |
| celery_beat | — | Fires scheduled retraining (polls every 60s) |

## Tests

```bash
cd backend && pip install -r requirements.txt && pytest
```

## License

AutoML Platform is source-available under the **[PolyForm Strict License 1.0.0](./LICENSE)** ([official license details](https://polyformproject.org/licenses/strict/1.0.0/)):

- ✅ Free to use for any noncommercial purpose (personal, research, education, nonprofit, etc.)
- 🚫 May not be sold or used commercially
- 🚫 May not be redistributed, modified, or forked-and-republished — all changes must go through a pull request on this repository (see [CONTRIBUTING.md](./CONTRIBUTING.md))

This is a "source-available" license, not an OSI-approved open-source license — it intentionally does not permit redistributing modified copies.

---

Made by [Dagistan Karadeniz](https://www.dagistankaradeniz.com)
