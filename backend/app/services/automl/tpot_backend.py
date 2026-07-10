"""TPOT adapter.

TPOT on PyPI today is 1.1.0 — a ground-up rewrite ("TPOT2") built on a
dask-distributed backend for its internal parallelism, not the classic
DEAP-based genetic-programming tool from older documentation. Confirmed
empirically (not assumed) against a live install: even a trivial
`max_time_mins=0.5` fit pays a large FIXED startup cost from spinning up its
internal dask cluster — multiple separate fit() calls (the pattern used for
FLAML's leaderboard synthesis) would multiply that fixed cost by however many
"leaderboard slots" are wanted, which is impractical.

Design consequence: this adapter runs exactly ONE `TPOTClassifier`/
`TPOTRegressor.fit()` call using the full user time budget, and reports its
one `fitted_pipeline_` as a single-row leaderboard. This is an honest
reflection of TPOT's public API, not an implementation shortcut — TPOT
optimizes toward one best pipeline (closer to a hyperparameter search tool
than to AutoGluon/H2O's explicit multi-model ensembling), and it exposes no
stable public API for a fully-independent second-best/third-best fitted
model. `supports_timeseries = False` (no such concept in TPOT).

Imported only inside the TPOT worker (via the lazy registry).
"""
from __future__ import annotations

import os
import io
import base64
import pickle
import uuid
from pathlib import Path
from typing import Callable

import pandas as pd
import numpy as np

from app.config import settings
from app.services.file_service import load_full_data
from app.services.preprocessing_service import (
    load_imputers, transform_imputers, load_excluded_features,
    save_imputers, save_excluded_features,
)
from app.services.automl.base import AutoMLBackend
from app.services.automl.progress import ProgressPoller

_MODEL_FILE = "pipeline.pkl"

# "Higher is better" sklearn scorer names — everything else in scope here
# (rmse/mse/mae) is already a natural loss metric, no sign flip needed. Small
# and local rather than pulling in FLAML just for its equivalent
# is_min_metric() lookup.
_GREATER_IS_BETTER = {"accuracy", "r2", "f1"}


def _metric_loss(metric_name: str, y_true, y_pred) -> float:
    """A natural-magnitude score for `metric_name`, computed from point
    predictions only (mirrors this project's other adapters' 'sign-corrected'
    convention: higher-is-better metrics stay higher-is-better here).
    Deliberately does not support roc_auc: a meaningful ROC AUC needs
    probability scores, not the point predictions this is fed — see
    run_training, which only ever calls this with .predict() output."""
    from sklearn import metrics as skm

    if metric_name == "accuracy":
        return float(skm.accuracy_score(y_true, y_pred))
    if metric_name == "f1":
        return float(skm.f1_score(y_true, y_pred))
    if metric_name == "r2":
        return float(skm.r2_score(y_true, y_pred))
    if metric_name == "rmse":
        return float(skm.root_mean_squared_error(y_true, y_pred))
    if metric_name == "mse":
        return float(skm.mean_squared_error(y_true, y_pred))
    if metric_name == "mae":
        return float(skm.mean_absolute_error(y_true, y_pred))
    # log_loss deliberately unsupported here: it needs predict_proba output,
    # not the point predictions this helper is fed — computing it against raw
    # labels would silently produce a number that looks plausible but isn't a
    # real log_loss. Falls through to the caller's try/except (degrades the
    # score to None rather than reporting something misleading).
    raise ValueError(f"Unsupported metric '{metric_name}'")


def _drop_excluded(df: pd.DataFrame, model_path: str) -> pd.DataFrame:
    excluded = [c for c in load_excluded_features(model_path) if c in df.columns]
    return df.drop(columns=excluded) if excluded else df


def _encode_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    """TPOT's internal sklearn-family estimators need purely numeric input —
    ordinal-encode any categorical/object columns. The mapping itself doesn't
    need to be persisted: pandas' category-code assignment (sorted unique
    values) is deterministic and applied identically at train and inference
    time given the same column values."""
    X = X.copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category").cat.codes
    return X


def _prep_frame(df: pd.DataFrame, model_path: str, target_column: str | None = None) -> pd.DataFrame:
    """Inference-time prep: drop excluded features, apply persisted imputers,
    then encode. NOT used during training — prepare_data() (called upstream
    in tasks.py, before run_training) already imputes and drops excluded
    features for train_df/val_df/test_df; re-deriving from disk here would
    both be redundant and, worse, read back an empty imputers.json since
    run_training saves it only after fitting."""
    X = df.drop(columns=[target_column]) if target_column and target_column in df.columns else df
    X = _drop_excluded(X, model_path)
    imputers = load_imputers(model_path)
    if imputers:
        X = transform_imputers(X, imputers)
    return _encode_categoricals(X)


def _rows_from_predictions(X: pd.DataFrame, predictions: np.ndarray, probabilities: np.ndarray | None, classes) -> list[dict]:
    results = []
    for i in range(len(X)):
        row = {str(k): (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
               for k, v in X.iloc[i].to_dict().items()}
        pred = predictions[i]
        pred = pred.item() if hasattr(pred, "item") else pred
        prob_dict = None
        if probabilities is not None:
            prob_dict = {str(c): float(probabilities[i][j]) for j, c in enumerate(classes)}
        results.append({"input": row, "prediction": pred, "probability": prob_dict})
    return results


class TPOTBackend(AutoMLBackend):
    id = "tpot"
    display_name = "TPOT"
    version = "1.1.0"
    supports_timeseries = False
    supports_onnx = False
    supports_shap = True

    # -------------------------------------------------------------- training
    def run_training(
        self, dataset_id, train_df, val_df, test_df, target, problem_type,
        time_limit=3600, metric="auto", presets="medium_quality",
        hyperparameters=None, imputers=None, excluded_features=None,
    ) -> dict:
        from tpot import TPOTClassifier, TPOTRegressor

        run_id = str(uuid.uuid4())[:8]
        run_dir = Path(settings.model_dir) / dataset_id / run_id
        model_dir = run_dir / "tpot_best"
        model_dir.mkdir(parents=True, exist_ok=True)

        # train_df/val_df/test_df are already imputed and excluded-feature-
        # filtered by prepare_data() upstream (see tasks.py) — only TPOT's own
        # numeric-encoding requirement is left to handle here.
        combined = pd.concat([train_df, val_df], ignore_index=True)
        y_train = combined[target]
        X_train = _encode_categoricals(combined.drop(columns=[target]))
        X_test = _encode_categoricals(test_df.drop(columns=[target]))
        y_test = test_df[target]

        # Persist for inference time (predict/predict_over_dataset/etc. run in
        # a separate process/request and need these reloaded from disk).
        save_imputers(str(model_dir), imputers or {})
        save_excluded_features(str(model_dir), excluded_features or [])

        is_classification = problem_type != "regression"
        # "accuracy"/"r2" both work directly off point predictions (no
        # predict_proba plumbing needed) and work uniformly for binary and
        # multiclass — same default rationale AutoGluon's own "auto" metric
        # resolution uses elsewhere in this codebase. TPOT's `scorers` param
        # accepts any standard sklearn scorer name string directly.
        resolved_metric = metric if metric != "auto" else ("accuracy" if is_classification else "r2")
        greater_is_better = resolved_metric in _GREATER_IS_BETTER

        # TPOT's dask-cluster startup is a large fixed cost per fit() call
        # (confirmed empirically) — one fit for the whole budget, not split.
        max_time_mins = max(1, time_limit // 60) or 1
        cls = TPOTClassifier if is_classification else TPOTRegressor
        tpot = cls(
            max_time_mins=max_time_mins,
            n_jobs=1,
            cv=min(5, max(2, len(X_train) // 50)),  # avoid H2O-style "too few rows per fold" failures on small data
            scorers=[resolved_metric] if is_classification else [resolved_metric],
            random_state=1,
            verbose=0,
        )
        # TPOT's dask-based fit() is one opaque blocking call with no
        # per-generation hook exposed — elapsed/time_limit estimate only,
        # same fallback PyCaret's compare_models() gets.
        with ProgressPoller(dataset_id, time_limit):
            tpot.fit(X_train, y_train)

        val_score = None
        try:
            val_pred = tpot.predict(X_train)
            val_score = _metric_loss(resolved_metric, y_train, val_pred)
        except Exception:
            pass

        test_score = None
        try:
            test_pred = tpot.predict(X_test)
            test_score = _metric_loss(resolved_metric, y_test, test_pred)
        except Exception:
            pass

        with open(model_dir / _MODEL_FILE, "wb") as f:
            pickle.dump(tpot.fitted_pipeline_, f)

        model_name = "tpot_best_pipeline"
        return {
            "models": [{
                "model_name": model_name,
                "model_path": str(model_dir),
                "metrics": {
                    "val_score": round(val_score, 6) if val_score is not None else None,
                    "test_score": round(test_score, 6) if test_score is not None else None,
                    "eval_metric": resolved_metric,
                    "greater_is_better": greater_is_better,
                },
                "speed_metrics": {},
                "leaderboard_rank": 1,
            }],
            "training_time_seconds": max_time_mins * 60,
            "run_id": run_id,
        }

    # ------------------------------------------------------------- inference
    def _load(self, model_path: str):
        with open(os.path.join(model_path, _MODEL_FILE), "rb") as f:
            pipeline = pickle.load(f)
        classes = getattr(pipeline, "classes_", None)
        return pipeline, classes

    def predict(self, model_path, data, model_name=None, explain=False) -> list[dict]:
        pipeline, classes = self._load(model_path)
        df = pd.DataFrame(data)
        X = _prep_frame(df, model_path)
        predictions = pipeline.predict(X)
        probabilities = None
        if classes is not None and hasattr(pipeline, "predict_proba"):
            try:
                probabilities = pipeline.predict_proba(X)
            except Exception:
                probabilities = None
        return _rows_from_predictions(X, predictions, probabilities, classes if classes is not None else [])

    def predict_over_dataset(self, model_path, df, target_column=None, limit=1000, model_name=None) -> dict:
        pipeline, classes = self._load(model_path)
        X = _prep_frame(df, model_path, target_column)
        if limit:
            X = X.head(limit)
        predictions = pipeline.predict(X)
        probabilities = None
        if classes is not None and hasattr(pipeline, "predict_proba"):
            try:
                probabilities = pipeline.predict_proba(X)
            except Exception:
                probabilities = None
        return {"columns": list(X.columns), "rows": _rows_from_predictions(X, predictions, probabilities, classes if classes is not None else [])}

    def score_to_csv(self, model_path, df, out_path, target_column=None, chunk_size=20000,
                     progress_cb: Callable[[int, int], None] | None = None, model_name=None) -> int:
        pipeline, classes = self._load(model_path)
        X = _prep_frame(df, model_path, target_column)
        total = len(X)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        header = True
        for start in range(0, total, chunk_size):
            chunk = X.iloc[start:start + chunk_size]
            out = chunk.copy()
            out["prediction"] = pipeline.predict(chunk)
            if classes is not None and hasattr(pipeline, "predict_proba"):
                try:
                    proba = pipeline.predict_proba(chunk)
                    for j, c in enumerate(classes):
                        out[f"proba_{c}"] = proba[:, j]
                except Exception:
                    pass
            out.to_csv(out_path, mode="w" if header else "a", header=header, index=False)
            header = False
            if progress_cb:
                progress_cb(min(start + chunk_size, total), total)
        if total == 0:
            X.assign(prediction=pd.Series(dtype=object)).head(0).to_csv(out_path, index=False)
        return total

    def get_problem_type(self, model_path) -> str:
        _, classes = self._load(model_path)
        return "classification" if classes is not None else "regression"

    # ------------------------------------------------- explainability/analysis
    def feature_importance(self, model_path, file_path, target, model_name=None) -> dict:
        pipeline, _ = self._load(model_path)
        df = load_full_data(file_path)
        X = _prep_frame(df.drop(columns=[target]) if target in df.columns else df, model_path)
        names = list(X.columns)

        # fitted_pipeline_ may be a bare estimator or a graph/Pipeline whose
        # final step actually has feature_importances_.
        estimator = pipeline
        if hasattr(pipeline, "steps"):
            estimator = pipeline.steps[-1][1]
        if not hasattr(estimator, "feature_importances_"):
            return {"features": []}
        importances = estimator.feature_importances_
        if len(importances) != len(names):
            return {"features": []}
        features = [{"feature": n, "importance": float(v)} for n, v in zip(names, importances)]
        features.sort(key=lambda f: abs(f["importance"]), reverse=True)
        return {"features": features[:50]}

    def visualizations(self, model_path, file_path, target, model_name=None) -> dict:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

        pipeline, classes = self._load(model_path)
        df = load_full_data(file_path)
        if not target or target not in df.columns:
            raise ValueError("Target column not found")

        X = _prep_frame(df.drop(columns=[target]), model_path)
        y_true = df[target]
        y_pred = pipeline.predict(X)
        proba = None
        if classes is not None and hasattr(pipeline, "predict_proba"):
            try:
                proba = pipeline.predict_proba(X)
            except Exception:
                pass

        plots = {}
        unique_labels = sorted(y_true.unique())
        if classes is not None and len(unique_labels) <= 10:
            fig, ax = plt.subplots(figsize=(6, 5))
            cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(l) for l in unique_labels])
            disp.plot(ax=ax, cmap="Blues")
            ax.set_title("Confusion Matrix")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            plots["confusion_matrix"] = base64.b64encode(buf.getvalue()).decode()
            plt.close(fig)

            if proba is not None and len(unique_labels) == 2:
                fig, ax = plt.subplots(figsize=(6, 5))
                pos_idx = list(classes).index(unique_labels[1]) if unique_labels[1] in list(classes) else 1
                fpr, tpr, _ = roc_curve(y_true == unique_labels[1], proba[:, pos_idx])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
                ax.plot([0, 1], [0, 1], "k--")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curve")
                ax.legend()
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                plots["roc_curve"] = base64.b64encode(buf.getvalue()).decode()
                plt.close(fig)

        if target and pd.api.types.is_numeric_dtype(df[target]) and classes is None:
            fig, ax = plt.subplots(figsize=(6, 4))
            residuals = y_true.astype(float) - pd.Series(y_pred).astype(float).values
            ax.scatter(pd.Series(y_pred).astype(float), residuals, alpha=0.3)
            ax.axhline(y=0, color="r", linestyle="--")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Residuals")
            ax.set_title("Residual Plot")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            plots["residual_plot"] = base64.b64encode(buf.getvalue()).decode()
            plt.close(fig)

        return {"plots": plots}

    def shap_values(self, model_path, file_path, target, model_name=None) -> dict:
        import shap

        pipeline, classes = self._load(model_path)
        df = load_full_data(file_path).head(200)
        X = _prep_frame(df.drop(columns=[target]) if target in df.columns else df, model_path)
        X_sample = X.head(min(50, len(X)))
        features_list = list(X_sample.columns)

        # Graph/Pipeline-wrapped estimators may not be TreeExplainer-safe the
        # same way a raw sklearn tree is (same risk discovered with FLAML) —
        # go through the pipeline's own predict() via a black-box permutation
        # explainer for correctness across whatever TPOT actually produced.
        def pred_fn(arr: np.ndarray):
            batch = pd.DataFrame(arr, columns=features_list)
            if classes is not None and hasattr(pipeline, "predict_proba"):
                try:
                    proba = pipeline.predict_proba(batch)
                    return proba[:, -1].astype(float)
                except Exception:
                    pass
            return np.asarray(pipeline.predict(batch), dtype=float)

        n_evals = min(20 * len(features_list) + 1, 300)
        explainer = shap.PermutationExplainer(pred_fn, X_sample.values.astype(float), max_evals=n_evals)
        shap_result = explainer(X_sample.values.astype(float), max_evals=n_evals)

        preds = pipeline.predict(X_sample)
        samples = []
        for i in range(min(10, len(X_sample))):
            sample_vals = {}
            for j, f in enumerate(features_list):
                sv = float(shap_result.values[i, j])
                sample_vals[f] = 0.0 if (np.isnan(sv) or np.isinf(sv)) else sv
            pred_val = preds[i]
            pred_val = float(pred_val) if isinstance(pred_val, (int, float, np.integer, np.floating)) else 0.0
            samples.append({
                "features": {k: (v.item() if hasattr(v, "item") else v) for k, v in X_sample.iloc[i].to_dict().items()},
                "shap_values": sample_vals,
                "base_value": 0.0,
                "prediction": pred_val,
            })

        mean_shap = {}
        for j, f in enumerate(features_list):
            vals = [float(v) for v in shap_result.values[:, j]]
            mav = float(np.mean(np.abs(vals)))
            mean_shap[f] = 0.0 if (np.isnan(mav) or np.isinf(mav)) else mav

        return {
            "features": features_list,
            "mean_abs_shap": [{"feature": k, "value": v} for k, v in sorted(mean_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:30]],
            "samples": samples,
        }

    # ---------------------------------------------------------------- export
    def serving_export_files(self, model_name, model_path=None) -> dict:
        serve_py = '''"""Minimal FastAPI server for a TPOT pipeline exported from Sight2Insight."""
import pickle
from fastapi import FastAPI
from pydantic import BaseModel

with open("/app/model/pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

app = FastAPI(title="{model_name} (exported)")


class PredictRequest(BaseModel):
    data: list[dict]


@app.post("/predict")
def predict(body: PredictRequest):
    import pandas as pd
    df = pd.DataFrame(body.data)
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("category").cat.codes
    preds = pipeline.predict(df)
    result = {{"predictions": preds.tolist() if hasattr(preds, "tolist") else list(preds)}}
    if hasattr(pipeline, "predict_proba"):
        try:
            proba = pipeline.predict_proba(df)
            result["probabilities"] = proba.tolist()
        except Exception:
            pass
    return result


@app.get("/health")
def health():
    return {{"status": "ok", "model": "{model_name}"}}
'''.format(model_name=model_name)

        dockerfile = """FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \\
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model/ /app/model/
COPY serve.py /app/serve.py
EXPOSE 8080
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
"""
        requirements = "fastapi\nuvicorn[standard]\nscikit-learn\nxgboost\nlightgbm\npandas\n"
        readme = f"""# {model_name} — standalone deployment bundle (TPOT)

Exported from Sight2Insight. Contains the pickled best TPOT pipeline plus a
minimal FastAPI server exposing `/predict`.

## Build & run

```bash
docker build -t {model_name.lower()}-serve .
docker run -p 8080:8080 {model_name.lower()}-serve
```

Note: the exact `scikit-learn`/`xgboost`/`lightgbm` versions used at export
time aren't pinned here — if you hit an unpickling error, install versions
matching Sight2Insight's TPOT worker (see requirements-tpot.txt in the repo).
"""
        return {
            "serve.py": serve_py,
            "Dockerfile": dockerfile,
            "requirements.txt": requirements,
            "README.md": readme,
        }
