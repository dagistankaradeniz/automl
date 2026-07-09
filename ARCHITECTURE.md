# Architecture

Detailed reference for the AutoML Platform — components, data model, request/task
flows, and the tech stack.

## 1. Overview

The platform lets a user go from raw tabular or time-series data to a deployed,
monitored model entirely through a web UI:

```
Project ─▶ Dataset (upload) ─▶ EDA (+ bias screening) ─▶ Training ─▶ Leaderboard
                                                                          │
                     ┌───────────┬───────────────┬────────────┬─────────┼─────────────┐
                     ▼           ▼               ▼            ▼         ▼             ▼
              Predictions   Drift          Scheduled    Champion /  Model export  Cohort /
              (+ votes)     monitoring     retraining   A-B compare (zip/Docker/  fairness
                     │                                                   ONNX)     analysis
                     ▼
             External API (API-key auth: per-model or stable champion endpoint)
```

Training branches on `problem_type`: **classification/regression** go through
AutoGluon's `TabularPredictor`; **time-series** goes through a separate
`TimeSeriesPredictor` flow with its own leaderboard metrics (MASE/WQL) and a
forecast chart instead of feature importance/SHAP.

Long-running work (dataset processing, EDA, training) is offloaded to **Celery
workers** so the API stays responsive. **Celery Beat** polls for due retraining
schedules.

## 2. Tech stack

### Frontend
- **React 18 + TypeScript**, bundled with **Vite 6**.
- **Tailwind CSS** design system (`src/index.css` component primitives, `tailwind.config.js`
  brand/slate palette, `tailwindcss-animate` for entrance animations).
- **React Router 6** for routing; a shared `ProjectLayout` shell wraps all project pages.
- **Recharts** for charts (leaderboard bars, forecast charts with confidence bands),
  **react-dropzone** for uploads, **cronstrue** for human-readable cron previews on the
  Schedules page.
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
  `worker_redirect_stdouts = False` (AutoGluon's parallel model fitting needs real
  file descriptors, not Celery's stdout proxy).
- **Celery Beat** runs `app.tasks.check_schedules` every 60s to trigger due training runs.
- Long-running training tasks use `acks_late=False, reject_on_worker_lost=False` so an
  OOM'd worker doesn't infinitely re-queue a run.

### Machine learning
- **AutoGluon** `TabularPredictor` trains and ranks a suite of models per tabular dataset;
  `TimeSeriesPredictor` (`autogluon.timeseries`) does the same for time-series datasets
  (own leaderboard metrics — MASE, WQL, MAPE, etc. — all "lower is better", sign-flipped
  the same way regression's loss metrics are).
- **scikit-learn** for the train/val/test split and diagnostic metrics.
- **SHAP** for per-prediction and global explanations (tabular only).
- **Evidently** for data/target drift reports.
- **matplotlib** (Agg) renders confusion matrix / ROC / residual plots server-side.
- **onnx / onnxruntime / skl2onnx** back the best-effort ONNX model export (F11) — AutoGluon's
  `.compile()` silently no-ops for unsupported model types rather than raising, so the export
  endpoint verifies an actual `.onnx` file landed on disk before returning success.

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
  `preprocessing_config`, `bias_report` (pre-training bias/fairness screening,
  computed alongside EDA), `excluded_features` (columns the user opted out of
  training, e.g. ones the bias report flagged — snapshotted onto each trained
  model so predictions stay consistent), `timeseries_config` (timestamp/item-ID
  column, forecast horizon, frequency — set when time-series training starts,
  reused to rebuild the same `TimeSeriesDataFrame` for forecasting later),
  `training_progress` (live time-budget-based progress while `status ==
  "processing"`, cleared when the run finishes).
- **ModelRecord** — one model from a training run: `model_name`, `model_path`,
  `metrics`, `speed_metrics`, `leaderboard_rank`, `model_status`
  (candidate/champion), `notes`, `tags`, `version`. One AutoGluon predictor
  directory holds every model from a run — callers must pass `model=<name>`
  when predicting/scoring to pin a specific ensemble member, otherwise
  AutoGluon silently substitutes its own "best" pick.
- **Prediction** — a stored inference: `input_data`, `prediction`,
  `prediction_probability`, optional `ground_truth`. Has many Votes.
- **PredictionJob** — an async batch-scoring job: `source_dataset_id`, `model_id`,
  `status`, `total_rows`/`processed_rows` progress, `result_path` (CSV).
- **Vote** — user feedback (`correct` / `incorrect`) on a prediction.
- **ApiKey** — per-project key for external inference. Stores a **SHA-256 hash**
  and a display `key_prefix` only; the raw key is shown once at creation. Scoped
  to one project; can call any model in that project (see
  [USER_MANUAL.md](./USER_MANUAL.md)).
- **TrainingSchedule** — cron-based retraining config (`cron_expression`,
  `time_limit`, `presets`, `last_run_at`, `next_run_at`).
- **DriftMetric** — a single computed drift measurement for a model/feature.
- **DriftReport** — a full drift run: reference vs. production dataset,
  `total_features`/`drifted_features` counts, `drift_detected`, detail JSON.

Status enums: `DatasetStatus` (uploaded → processing → eda_complete → preprocessed
→ ready), `TrainingStatus` (pending/running/completed/failed), `ModelStatus`
(candidate/champion in practice — a third `challenged` value is defined but not
currently set by any code path), `BatchJobStatus` (pending/running/completed/failed),
`ProblemType` (classification/regression — time-series datasets store
`"timeseries"` in the same free-text `problem_type` column rather than a third
enum member).

## 5. Request & task flows

### Dataset upload
1. `POST /api/datasets/upload` streams the file to `/data/uploads` and creates a
   `Dataset` row.
2. It enqueues `process_dataset`, which reads the file, computes per-column metadata,
   and sets status to `ready`.

### Training (tabular)
1. `POST /api/training/start` marks the dataset `processing` and enqueues
   `train_models_task`.
2. The task splits the data (`prepare_data`), fits an AutoGluon `TabularPredictor`
   (`run_training`), then writes one `ModelRecord` per leaderboard entry. A
   `TrainingProgressCallback` streams live progress into `Dataset.training_progress`.
3. Model artifacts are saved to `/data/models/<dataset_id>/<run_id>/`. Previous run
   directories for the dataset are deleted to reclaim disk. `excluded_features`
   is snapshotted at training time so later predictions drop the same columns.
4. Explainability/diagnostics are computed on demand by dedicated endpoints
   (feature importance, SHAP, visualizations, cohort analysis) — these are
   **synchronous** route handlers so FastAPI runs the heavy work in a
   threadpool instead of blocking the event loop.

### Training (time series)
1. `POST /api/timeseries/start` takes a target column plus a timestamp column
   and optional item-ID column, stores the mapping in `Dataset.timeseries_config`,
   marks the dataset `processing`, and enqueues `train_timeseries_task`.
2. The task builds a `TimeSeriesDataFrame` (`prepare_timeseries_data`) and fits an
   AutoGluon `TimeSeriesPredictor` (`run_timeseries_training`), writing one
   `ModelRecord` per leaderboard entry with sign-flipped MASE/WQL-style scores
   (all built-in AutoGluon time-series metrics are "lower is better").
3. `GET /api/timeseries/forecast/{model_id}` reloads the predictor, re-predicts
   with `model=<name>` pinned, and returns historical values plus the forecast
   (mean + 10th/90th percentile band) for the leaderboard's forecast chart.

### Champion promotion & A/B comparison
- `POST /api/training/champion` marks one or more `ModelRecord`s `champion` and
  the rest of that project's models `candidate`.
- `POST /api/training/compare` (F7) scores the current champion and a chosen
  challenger on the *same* labeled dataset (not their original, possibly
  different, leaderboard test splits) and reports a real winner + delta.
- `POST /api/predictions/external/champion` (F5) is the stable serving
  endpoint: it always resolves to whichever model is champion right now (or
  the top-ranked model if none is set), so integrations never need to update
  a `model_id` after promoting a new champion. See [USER_MANUAL.md](./USER_MANUAL.md).

### Model export
- `GET /api/training/models/{id}/download` — the raw AutoGluon predictor
  directory, zipped.
- `GET /api/training/models/{id}/export/dockerfile` (F11) — the same bundle
  plus a generated `serve.py`, `Dockerfile`, and `requirements.txt` so the
  model can be built and run completely outside this app.
- `GET /api/training/models/{id}/export/onnx` (F11) — best-effort: calls
  AutoGluon's `.compile()` then checks for an actual `.onnx` file on disk
  (compile() silently no-ops for unsupported model types instead of raising),
  returning a clear 400 if nothing was produced.

### Cohort / fairness analysis
- Pre-training: EDA (`run_eda_task`) also runs a heuristic bias screen
  (`bias_service.run_bias_detection`) — protected-attribute name matching,
  underrepresented subgroups — stored on `Dataset.bias_report` and surfaced
  before training so flagged columns can be excluded.
- Post-training (F12): `GET /api/training/leaderboard/{project_id}/cohort-analysis/{model_id}`
  scores the model on its own dataset, then slices the chosen metric by each
  categorical column (`bias_service.run_cohort_analysis`), flagging any
  subgroup performing >15% worse than the overall average.

### Scheduled retraining
- `celery_beat` runs `check_schedules` every 60s. For each active `TrainingSchedule`,
  it seeds/advances `next_run_at` from the cron expression (`croniter`) and enqueues
  `train_models_task` when due.

### Predictions
- **Internal (UI):** `POST /api/predictions/predict` runs inference, optionally with
  SHAP explanations, and persists each `Prediction`. Large files go through
  `POST /api/predictions/batch` (a `PredictionJob`, processed by `batch_score_task`)
  instead of the ≤1,000-row interactive path.
- **External (programmatic):** `POST /api/predictions/external/predict` (pin a
  specific model) or `POST /api/predictions/external/champion` (F5, always the
  current champion) — both require an `X-API-Key` header. The `require_api_key`
  dependency validates the key, stamps `last_used_at`, and restricts callers to
  models within the key's project. Full usage guide: [USER_MANUAL.md](./USER_MANUAL.md).

### Drift
- Drift is computed with Evidently by comparing a reference dataset to newly uploaded
  data, producing `DriftMetric` rows plus a summarized `DriftReport`.

## 6. Security notes

- **CORS** is restricted to a configurable allowlist (`CORS_ORIGINS`), not a wildcard.
  Credentials are only enabled for non-wildcard origins (per the CORS spec).
- **API keys** are stored hashed (SHA-256); only a prefix is retained for display.
  Each key is scoped to one project and can call any model within it, but never
  models in other projects (enforced per-request, not just in the UI).
- The **internal REST API has no authentication** — it's designed for the
  frontend on a trusted network. Only the `external/*` prediction routes are
  key-gated. See the security note in [USER_MANUAL_ADVANCED.md](./USER_MANUAL_ADVANCED.md)
  before exposing the backend beyond localhost.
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
    tasks.py           # process_dataset, run_eda_task, train_models_task,
                        # train_timeseries_task, batch_score_task, check_schedules
    models/            # SQLAlchemy models
    schemas/           # Pydantic schemas
    routers/           # projects, datasets, eda, training, timeseries, predictions,
                        # drift, api_keys, schedules
    services/          # file, eda, training, timeseries, prediction, preprocessing,
                        # bias (pre-training screening + post-training cohort analysis),
                        # drift logic
  alembic/             # migrations (env.py + versions/)
  tests/               # pytest suite
frontend/
  src/
    api/               # centralized API client
    components/        # ProjectLayout shell, Header, Footer, Dialog, ModalPage, ActionStatus
    pages/             # one page per feature area
    index.css          # Tailwind design-system primitives
docker-compose.yml     # six-service stack
start.sh / stop.sh     # lifecycle scripts
```
