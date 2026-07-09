# AutoML Platform

[![License: PolyForm Strict 1.0.0](https://img.shields.io/badge/License-PolyForm%20Strict%201.0.0-blue.svg)](./LICENSE)

A full-stack AutoML platform: upload tabular data, auto-train and compare models,
serve predictions, and monitor drift — all from a web UI.

Upload a CSV/Excel dataset → run EDA → train models with [AutoGluon](https://auto.gluon.ai/)
→ compare them on a leaderboard (with feature importance, SHAP, and diagnostic plots)
→ serve predictions (UI or API key) → schedule retraining → monitor data/target drift.

## Stack

| Layer | Tech |
|-------|------|
| Frontend | React 18 · TypeScript · Vite · Tailwind CSS |
| Backend | FastAPI (async) · SQLAlchemy 2 · Pydantic |
| Workers | Celery + Celery Beat (Redis broker) |
| ML | AutoGluon · scikit-learn · SHAP · Evidently |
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
