# User Manual — Advanced: Full Internal API Reference

This is the full reference for the platform's **internal REST API** — the
same API the web UI itself calls. For API-key-authenticated predictions
(the part external integrations should use), see
[USER_MANUAL.md](./USER_MANUAL.md).

Interactive, always-up-to-date API docs (Swagger UI) are also available at
**http://localhost:8000/docs** whenever the backend is running.

---

## Security note

The internal API has **no authentication built in** — it's designed to be
used by the frontend on a trusted network. If you expose the backend
publicly, put it behind a reverse proxy / VPN / firewall and only expose the
API-key-gated `external/*` prediction routes (see
[USER_MANUAL.md](./USER_MANUAL.md)) to the open internet, or add your own
auth layer in front of everything below.

Base URL for all routes below: `http://localhost:8000`.

---

## Projects — `/api/projects`
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/projects` | Create a project |
| GET | `/api/projects` | List projects |
| GET | `/api/projects/{project_id}` | Get one project |
| PUT | `/api/projects/{project_id}` | Update a project |
| DELETE | `/api/projects/{project_id}` | Delete a project (and its datasets/models) |

## Datasets — `/api/datasets`
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/datasets/upload` | Upload a CSV/Excel file (multipart form: `project_id`, `file`) |
| GET | `/api/datasets?project_id=` | List datasets in a project |
| GET | `/api/datasets/{dataset_id}` | Get dataset metadata/status |
| GET | `/api/datasets/{dataset_id}/preview` | Preview rows/columns |
| DELETE | `/api/datasets/{dataset_id}` | Delete a dataset |

## EDA — `/api/eda`
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/eda/run/{dataset_id}` | Kick off EDA + bias screening (async) |
| GET | `/api/eda/results/{dataset_id}` | Get EDA results |
| POST | `/api/eda/preprocessing` | Save preprocessing config (imputation etc.) |
| POST | `/api/eda/excluded-features` | Save which columns to exclude from training |

## Training — `/api/training`
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/training/start` | Start a tabular (classification/regression) training run |
| GET | `/api/training/models/{project_id}` | List models in a project |
| PUT | `/api/training/models/{model_id}` | Update model notes/tags/version |
| GET | `/api/training/models/{model_id}/download` | Download the raw AutoGluon bundle (.zip) |
| GET | `/api/training/models/{model_id}/export/dockerfile` | Export a standalone Dockerfile + serve.py bundle |
| GET | `/api/training/models/{model_id}/export/onnx` | Best-effort ONNX export (works for RF/ExtraTrees/NeuralNetTorch only) |
| GET | `/api/training/leaderboard/{project_id}` | Ranked leaderboard for a project |
| GET | `/api/training/leaderboard/{project_id}/feature-importance/{model_id}` | Feature importance |
| GET | `/api/training/leaderboard/{project_id}/visualizations/{model_id}` | Diagnostic plots |
| GET | `/api/training/leaderboard/{project_id}/cohort-analysis/{model_id}` | Performance-by-subgroup (bias/fairness) analysis |
| GET | `/api/training/leaderboard/{project_id}/shap/{model_id}` | SHAP values |
| GET | `/api/training/jobs/{dataset_id}` | Training job history for a dataset |
| GET | `/api/training/preprocessing/{dataset_id}` | Get saved target/problem-type/preprocessing config |
| POST | `/api/training/champion` | Mark model(s) as champion: `{"model_ids": [...]}` |
| POST | `/api/training/compare` | A/B compare champion vs. a challenger on a labeled dataset |

## Time series — `/api/timeseries`
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/timeseries/start` | Start a time-series (forecasting) training run |
| GET | `/api/timeseries/forecast/{model_id}` | Historical + forecast data with confidence band, for charting |

## Predictions — `/api/predictions`
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/predictions/predict` | Run a prediction from a source dataset (UI use, no key) |
| POST | `/api/predictions/batch` | Start an async batch-scoring job |
| GET | `/api/predictions/batch/list/{project_id}` | List batch jobs |
| GET | `/api/predictions/batch/status/{job_id}` | Poll batch job status |
| GET | `/api/predictions/batch/download/{job_id}` | Download batch job results (CSV) |
| GET | `/api/predictions/detail/{source_id}` | Prediction run details |
| GET | `/api/predictions/download/{source_id}` | Download a prediction run as CSV |
| POST | `/api/predictions/external/predict` | API-key-authenticated single-model inference — see [USER_MANUAL.md](./USER_MANUAL.md) |
| POST | `/api/predictions/external/champion` | API-key-authenticated champion inference — see [USER_MANUAL.md](./USER_MANUAL.md) |
| GET | `/api/predictions?model_id=` | List raw prediction records |
| GET | `/api/predictions/history/{project_id}` | Prediction history for a project |
| POST | `/api/predictions/vote` | Record a thumbs-up/down on a prediction |

## Drift — `/api/drift`
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/drift/run` | Run a drift report against new data (multipart: `model_id`, `file` or `production_dataset_id`) |
| GET | `/api/drift/history/{project_id}` | Drift report history |
| GET | `/api/drift/detail/{report_id}` | One drift report |
| GET | `/api/drift/metrics/{model_id}` | Drift metrics for a model |
| GET | `/api/drift/report/{model_id}` | Latest drift report for a model |

## API Keys — `/api/api-keys`
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/api-keys/{project_id}` | List keys (prefix only, never the raw key) |
| POST | `/api/api-keys/{project_id}` | Create a key — returns the raw key **once** |
| DELETE | `/api/api-keys/{key_id}` | Permanently delete a key |
| POST | `/api/api-keys/{key_id}/toggle` | Activate/deactivate a key |

## Schedules — `/api/schedules`
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/schedules/{project_id}` | List retraining schedules |
| POST | `/api/schedules/{project_id}` | Create a cron-based retraining schedule |
| DELETE | `/api/schedules/{schedule_id}` | Delete a schedule |
| POST | `/api/schedules/{schedule_id}/toggle` | Enable/disable a schedule |

---

For API-key-authenticated predictions, see [USER_MANUAL.md](./USER_MANUAL.md).
