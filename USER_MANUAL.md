# User Manual — Predictions API & API Keys

This manual covers how to call the AutoML Platform's **prediction API**
programmatically: generating an API key and using it to get predictions from
a trained model. For the full internal REST API reference (projects,
datasets, training, drift, schedules, etc.), see
[USER_MANUAL_ADVANCED.md](./USER_MANUAL_ADVANCED.md).

Interactive, always-up-to-date API docs (Swagger UI) are also available at
**http://localhost:8000/docs** whenever the backend is running.

---

## 1. Two ways to talk to the platform

| | Auth | Who it's for |
|---|---|---|
| **Internal REST API** (`/api/projects`, `/api/datasets`, `/api/training`, …) | None | The web UI itself. See [USER_MANUAL_ADVANCED.md](./USER_MANUAL_ADVANCED.md). |
| **External inference API** (`/api/predictions/external/*`) | `X-API-Key` header, required | Your own apps/services/scripts getting predictions out of a trained model. Covered below. |

**Important:** the internal API has no authentication built in — it's designed
to be used by the frontend on a trusted network. If you expose the backend
publicly, put it behind a reverse proxy / VPN / firewall and only expose the
`external/*` prediction routes (or add your own auth layer) to the open
internet. API keys only gate the `external/*` prediction endpoints described
below.

---

## 2. API keys: what they are and what they can/can't do

- An API key is created **for one project** and stays scoped to that project
  forever — there is no global or multi-project key.
- A key can call **any model inside its project**, not just one specific
  model. It cannot see or touch other projects, even if you pass a valid
  `model_id` that belongs elsewhere (you'll get a `403`).
- Keys are stored as a **SHA-256 hash** — the raw key (`aml_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`)
  is shown to you exactly once at creation time and is not recoverable after
  that. If you lose it, delete the key and create a new one.
- Keys can be **deactivated** (soft toggle, reversible) or **deleted**
  (permanent) at any time from the project's API Keys page.
- Every successful call updates the key's `last_used_at` timestamp, visible
  in the UI, so you can audit whether a key is still in use before deleting
  it.
- A missing/unknown/deactivated key returns `401 Unauthorized`. A valid key
  used against a model from a *different* project returns `403 Forbidden`.

---

## 3. Step-by-step: generate a key

### Option A — Web UI
1. Open the project → **API Keys** in the sidebar.
2. Click **New API Key**, give it a name (e.g. `prod-integration`, `staging-bot`).
3. Copy the key shown in the dialog immediately — it will not be shown again.

### Option B — curl
```bash
curl -X POST http://localhost:8000/api/api-keys/<PROJECT_ID> \
  -H "Content-Type: application/json" \
  -d '{"name": "my-integration"}'
```

Response:
```json
{
  "id": "b3f1...",
  "project_id": "<PROJECT_ID>",
  "name": "my-integration",
  "key_prefix": "aml_a1b2c3",
  "active": true,
  "created_at": "2026-07-09T18:00:00",
  "raw_key": "aml_a1b2c3d4e5f6...   <- copy this now, shown once"
}
```

Keep `raw_key`. Every subsequent request authenticates with it via the
`X-API-Key` header — never a query parameter or in the URL.

---

## 4. Step-by-step: use the key to get predictions

There are two inference endpoints. Pick based on whether you want to pin a
specific model or always get whatever the project's current best model is.

### 4a. Predict with a specific model — `POST /api/predictions/external/predict`

Use this when you explicitly track a `model_id` (e.g. you're A/B testing two
models yourself, or you deliberately want a frozen, specific model version).

```bash
curl -X POST http://localhost:8000/api/predictions/external/predict \
  -H "X-API-Key: aml_a1b2c3d4e5f6..." \
  -H "Content-Type: application/json" \
  -d '{
        "model_id": "<MODEL_UUID>",
        "data": [
          { "feature1": 1.2, "feature2": "some_category" },
          { "feature1": 3.4, "feature2": "another_category" }
        ]
      }'
```

Response — one entry per input row, in order:
```json
[
  { "input": { "feature1": 1.2, "feature2": "some_category" }, "prediction": 0, "probability": 0.87 },
  { "input": { "feature1": 3.4, "feature2": "another_category" }, "prediction": 1, "probability": 0.62 }
]
```
`probability` is present for classification models and `null` for regression.

### 4b. Predict with the project's champion — `POST /api/predictions/external/champion` (recommended)

Use this for production integrations. There's no `model_id` in the request —
the server always resolves to whichever model is currently marked
**champion** in the project (or the top-ranked model on the leaderboard if
none has been explicitly promoted). When you retrain and promote a new
champion later, **this URL and your integration code never change.**

```bash
curl -X POST http://localhost:8000/api/predictions/external/champion \
  -H "X-API-Key: aml_a1b2c3d4e5f6..." \
  -H "Content-Type: application/json" \
  -d '{
        "data": [
          { "feature1": 1.2, "feature2": "some_category" }
        ]
      }'
```

Response:
```json
{
  "model_id": "1e2d3c4b-...",
  "model_name": "WeightedEnsemble",
  "is_champion": true,
  "predictions": [
    { "input": { "feature1": 1.2, "feature2": "some_category" }, "prediction": 0, "probability": 0.87 }
  ]
}
```

**Promoting a champion:** in the Leaderboard page, select a model and mark
it champion (or call `POST /api/training/champion` with `{"model_ids": ["<MODEL_UUID>"]}`,
internal API, no key needed since it's an operator action from the UI/trusted
network — see [USER_MANUAL_ADVANCED.md](./USER_MANUAL_ADVANCED.md)).

### 4c. Python example

```python
import requests

API_KEY = "aml_a1b2c3d4e5f6..."
BASE = "http://localhost:8000/api/predictions"

resp = requests.post(
    f"{BASE}/external/champion",
    headers={"X-API-Key": API_KEY},
    json={"data": [{"feature1": 1.2, "feature2": "some_category"}]},
)
resp.raise_for_status()
result = resp.json()
print(result["model_name"], result["predictions"])
```

### Error responses to handle

| Status | Meaning |
|---|---|
| `401` | Missing, unknown, or deactivated `X-API-Key`. |
| `403` | Key is valid but the `model_id` belongs to a different project. |
| `404` | Model/champion not found (e.g. project has no trained models yet, or bad `model_id`). |
| `500` | Inference itself failed (e.g. input data missing a required feature column). |

---

## 5. Best practices

- **Prefer the champion endpoint** (§4b) for anything you're integrating
  long-term — it survives retraining without code changes.
- **One key per integration/environment** (e.g. separate keys for staging
  and prod) so you can revoke one without affecting the other, and so
  `last_used_at` tells you which integration is actually active.
- **Never commit the raw key** to source control — treat it like a password.
  If it leaks, delete it immediately from the API Keys page and issue a new
  one.
- **Deactivate before deleting** if you're not sure whether something still
  depends on a key — deactivation is instantly reversible, deletion is not.

---

For the full internal API (projects, datasets, EDA, training, time series,
drift, schedules), see [USER_MANUAL_ADVANCED.md](./USER_MANUAL_ADVANCED.md).
