# Sight2Insight — Feature Roadmap & Gap Analysis

_Automated EDA & Predictive Leaderboard._

This document compares the current app against mainstream AutoML / MLOps platforms
(DataRobot, H2O Driverless AI, Google Vertex AI AutoML, PyCaret, MLflow) and lists
candidate features to build next. Reference items by their **ID** (e.g. "implement F1")
when asking me to build one.

_Last updated: 2026-07-08._

---

## ✅ What the app already has

- Project / dataset management (upload CSV/Excel, per-project organization)
- Automated **EDA** (types, missing values, stats, correlations, suggestions)
- **Missing-data handling** — imputation (mean/median/mode/constant) & deletion (drop rows/column),
  fit on train only (no leakage), imputers persisted and reused at inference
- **AutoGluon training** with configurable target, problem type, metric, presets, time limit, hyperparameters
- **Leaderboard** with model comparison, feature importance, SHAP, confusion matrix / ROC / residual plots
- **Champion selection** (champion / candidate / challenged status)
- **Scheduled retraining** (cron via Celery Beat)
- **Drift monitoring** (reference vs production dataset, per-feature drift)
- **Predictions** — interactive preview (≤1,000 rows) + async **batch scoring for large files** with progress
- **Programmatic inference** via API keys (`/predictions/external/predict`)
- **Audit timestamps** — every table has `created_at` + auto-updating `updated_at`
- Model artifact download (zip); on-delete cleanup of DB rows + model/upload/batch files

---

## Candidate features (by recommended priority)

Legend — **Value**: user impact · **Effort**: rough build size · **Builds on**: existing pieces to reuse.

### Tier 1 — foundational (recommended first)

| ID | Feature | Value | Effort | Notes / builds on |
|----|---------|-------|--------|-------------------|
| **F1** | **Authentication & multi-user + RBAC** | High | High | No login today — anyone can see/act on everything. Prerequisite for a shared tool and for meaningful audit trails. |
| **F2** | **Audit log / activity feed** ("who changed what, when") | High | Medium | Natural next step after the `updated_at` work; pairs with F1. Add an `audit_events` table + per-project activity view. |
| **F3** | **Notifications & alerts** (email/Slack on training done, job failed, drift detected) | High | Low | Quick win. Hook into existing Celery tasks + drift detection. |

### Tier 2 — leverage what already exists

| ID | Feature | Value | Effort | Notes / builds on |
|----|---------|-------|--------|-------------------|
| **F4** | **Drift → automated retraining** (trigger retrain when drift detected) | High | Low–Med | Both halves already exist (drift detection + scheduled training) — just link them. |
| **F5** | **Stable champion serving endpoint** (fixed URL that always points at the current champion) | High | Medium | Extends API-key inference; decouples callers from specific model IDs. |
| **F6** | **Real model versioning & registry stages** (staging → production, promote/approve workflow) | Medium | Medium | You have a `version` string + champion flag; add lifecycle stages + approval. MLflow-style. |
| **F7** | **A/B testing / challenger evaluation** (compare champion vs challenger on live/holdout data) | Medium | Medium | You already have champion/candidate/challenged statuses. |

### Tier 3 — capability expansion

| ID | Feature | Value | Effort | Notes / builds on |
|----|---------|-------|--------|-------------------|
| **F8** | **Time-series forecasting** | Medium | Med–High | AutoGluon supports it; add as a distinct problem type with time/horizon config. |
| **F9** | **Automated feature engineering** (date→lags, interactions, encodings surfaced to user) | Medium | Med–High | AutoGluon does some internally; expose/extend it. |
| **F10** | **Dataset versioning & lineage** (which exact data produced a model) | Medium | Medium | Per-run model dirs already exist; add dataset snapshots/hashes. |
| **F11** | **Model export in portable formats** (ONNX / pickle / Dockerfile) | Medium | Medium | You already offer zip download of the predictor. |
| **F12** | **Bias / fairness & cohort analysis** (metrics across subgroups) | Medium | Medium | Governance; slice metrics by categorical segments. |
| **F13** | **Cost / compute tracking** (time & resource per run) | Low | Low | You already store `training_time_seconds`; aggregate + display. |

---

## Recommended sequence

1. **F1 Authentication & RBAC** — unlocks everything else for real/shared use.
2. **F2 Audit log** — completes the timestamp/accountability story.
3. **F4 Drift → auto-retrain** + **F5 Champion serving endpoint** — high value, mostly wiring existing parts.
4. **F3 Notifications** — quick UX win, can be done anytime.
5. Then Tier 2/3 as needed.

---

## Sources

- [DataRobot vs H2O.ai vs Google AutoML comparison](https://www.dsstream.com/post/comparison-of-ai-data-analytics-platforms-datarobot-vs-h2o-ai-vs-google-automl)
- [Top 10 AI AutoML Platforms 2026](https://www.devopsschool.com/blog/top-10-ai-automl-platforms-in-2025-features-pros-cons-comparison/)
- [H2O AutoML documentation](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html)
- [Databricks — MLOps Frameworks Complete Guide](https://www.databricks.com/blog/mlops-frameworks-complete-guide-tools-and-platforms-production-ml)
- [ml-ops.org — MLOps Principles](https://ml-ops.org/content/mlops-principles)
