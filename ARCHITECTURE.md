# Architecture

Detailed reference for the AutoML Platform — components, data model, request/task
flows, and the tech stack.

## 1. Overview

The platform lets a user go from raw tabular data to a deployed, monitored model
entirely through a web UI:

```
Project ─▶ Dataset (upload) ─▶ EDA ─▶ Training (AutoGluon) ─▶ Leaderboard
                                                   │
                     ┌─────────────────────────────┼─────────────────────────┐
                     ▼                              ▼                         ▼
                Predictions (+ votes)         Drift monitoring        Scheduled retraining
                     │
                     ▼
             External API (API-key auth)
```

Long-running work (dataset processing, EDA, training) is offloaded to **Celery
workers** so the API stays responsive. **Celery Beat** polls for due retraining
schedules.

## 2. Tech stack

### Frontend
- **React 18 + TypeScript**, bundled with **Vite 6**.
- **Tailwind CSS** design system (`src/index.css` component primitives, `tailwind.config.js`
  brand/slate palette, `tailwindcss-animate` for entrance animations).
- **React Router 6** for routing; a shared `ProjectLayout` shell wraps all project pages.
- **Recharts** for charts, **react-dropzone** for uploads.
- API access is centralized in `src/api/index.ts` against a relative `/api` base
  (the Vite dev server proxies `/api` → backend; see `vite.config.ts`).

### Backend
- **FastAPI** (async) with routers per domain under `app/routers/`.
- **SQLAlchemy 2.0** with both an **async engine** (request handlers) and a **sync
  engine** (`SyncSession`, used inside Celery tasks and CPU-heavy endpoints).
- **Pydantic v2** schemas (`app/schemas/`) for request/response validation.
- **Alembic** migrations (`backend/alembic/`), run automatically on startup.

### Async processing
- **Celery** worker (`app.celery_worker`) with a **Redis** broker + result backend.
- **Celery Beat** runs `app.tasks.check_schedules` every 60s to trigger due training runs.

### Machine learning
- **AutoGluon** (`TabularPredictor`) trains and ranks a suite of models per dataset.
- **scikit-learn** for the train/val/test split and diagnostic metrics.
- **SHAP** for per-prediction and global explanations.
- **Evidently** for data/target drift reports.
- **matplotlib** (Agg) renders confusion matrix / ROC / residual plots server-side.

### Data & infra
- **PostgreSQL 16** (primary store), **Redis 7** (broker).
- **Docker Compose** orchestrates six services; images build from
  `backend/Dockerfile` (python:3.12-slim) and `frontend/Dockerfile` (node:22-alpine).

## 3. Services (Docker Compose)

| Service | Image / build | Purpose |
|---------|---------------|---------|
| `frontend` | node:22-alpine (dev target) | Vite dev server on :5173 |
| `backend` | python:3.12-slim | FastAPI/uvicorn on :8000; runs migrations on boot |
| `celery_worker` | python:3.12-slim | Executes dataset processing, EDA, training |
| `celery_beat` | python:3.12-slim | Emits scheduled retraining tasks |
| `postgres` | postgres:16-alpine | Database (volume `pgdata`) |
| `redis` | redis:7-alpine | Celery broker + result backend |

Shared volumes: `data` (uploads at `/data/uploads`, models at `/data/models`),
`pgdata` (database).

## 4. Data model

Defined in `app/models/db_models.py` (all PKs are UUIDs).

- **Project** — top-level container. Has many Datasets and ModelRecords.
- **Dataset** — an uploaded file plus derived metadata: `row_count`, `column_count`,
  `columns_meta`, `target_column`, `problem_type`, `status`, `eda_results`,
  `preprocessing_config`.
- **ModelRecord** — one model from a training run: `model_name`, `model_path`,
  `metrics`, `speed_metrics`, `leaderboard_rank`, `model_status`
  (candidate/champion/challenged), `notes`, `tags`, `version`.
- **Prediction** — a stored inference: `input_data`, `prediction`,
  `prediction_probability`, optional `ground_truth`. Has many Votes.
- **Vote** — user feedback (`correct` / `incorrect`) on a prediction.
- **ApiKey** — per-project key for external inference. Stores a **SHA-256 hash**
  and a display `key_prefix` only; the raw key is shown once at creation.
- **TrainingSchedule** — cron-based retraining config (`cron_expression`,
  `time_limit`, `presets`, `last_run_at`, `next_run_at`).
- **DriftMetric** — a computed drift measurement for a model.

Status enums: `DatasetStatus` (uploaded → processing → eda_complete → preprocessed
→ ready), `TrainingStatus` (pending/running/completed/failed), `ModelStatus`,
`ProblemType` (classification/regression).

## 5. Request & task flows

### Dataset upload
1. `POST /api/datasets/upload` streams the file to `/data/uploads` and creates a
   `Dataset` row.
2. It enqueues `process_dataset`, which reads the file, computes per-column metadata,
   and sets status to `ready`.

### Training
1. `POST /api/training/start` marks the dataset `processing` and enqueues
   `train_models_task`.
2. The task splits the data (`prepare_data`), fits an AutoGluon `TabularPredictor`
   (`run_training`), then writes one `ModelRecord` per leaderboard entry.
3. Model artifacts are saved to `/data/models/<dataset_id>/<run_id>/`. Previous run
   directories for the dataset are deleted to reclaim disk.
4. Explainability/diagnostics are computed on demand by dedicated endpoints
   (feature importance, SHAP, visualizations) — these are **synchronous** route
   handlers so FastAPI runs the heavy work in a threadpool instead of blocking the
   event loop.

### Scheduled retraining
- `celery_beat` runs `check_schedules` every 60s. For each active `TrainingSchedule`,
  it seeds/advances `next_run_at` from the cron expression (`croniter`) and enqueues
  `train_models_task` when due.

### Predictions
- **Internal (UI):** `POST /api/predictions/predict` runs inference, optionally with
  SHAP explanations, and persists each `Prediction`.
- **External (programmatic):** `POST /api/predictions/external/predict` requires an
  `X-API-Key` header. The `require_api_key` dependency validates the key, stamps
  `last_used_at`, and restricts callers to models within the key's project.

### Drift
- Drift is computed with Evidently by comparing a reference dataset to newly uploaded
  data, producing `DriftMetric` rows and a summarized report.

## 6. Security notes

- **CORS** is restricted to a configurable allowlist (`CORS_ORIGINS`), not a wildcard.
  Credentials are only enabled for non-wildcard origins (per the CORS spec).
- **API keys** are stored hashed (SHA-256); only a prefix is retained for display.
- The React UI talks to the API same-origin via the `/api` proxy; the internal
  backend hostname is never exposed to the browser.

## 7. Configuration

Backend settings (`app/config.py`, overridable via `backend/.env` / environment):

| Setting | Default | Purpose |
|---------|---------|---------|
| `DATABASE_URL` | postgres (asyncpg) | Async DB URL (sync URL derived from it) |
| `REDIS_URL` / `CELERY_BROKER_URL` | redis://redis:6379/0 | Broker & backend |
| `UPLOAD_DIR` | /data/uploads | Uploaded dataset storage |
| `MODEL_DIR` | /data/models | Trained model artifacts |
| `CORS_ORIGINS` | localhost:5173, localhost:3000 | Allowed browser origins |
| `SECRET_KEY` | change-me-in-production | App secret |

## 8. Repository layout

```
backend/
  app/
    main.py            # FastAPI app, CORS, router wiring, startup migrations
    config.py          # Pydantic settings
    database.py        # async + sync engines, migration runner
    auth.py            # API-key auth dependency
    celery_worker.py   # Celery app + Beat schedule
    tasks.py           # process_dataset, run_eda_task, train_models_task, check_schedules
    models/            # SQLAlchemy models
    schemas/           # Pydantic schemas
    routers/           # projects, datasets, eda, training, predictions, drift, api_keys, schedules
    services/          # file, eda, training, prediction, drift logic
  alembic/             # migrations (env.py + versions/)
  tests/               # pytest suite
frontend/
  src/
    api/               # centralized API client
    components/        # ProjectLayout shell, ModalPage, ActionStatus
    pages/             # one page per feature area
    index.css          # Tailwind design-system primitives
docker-compose.yml     # six-service stack
start.sh / stop.sh     # lifecycle scripts
```
