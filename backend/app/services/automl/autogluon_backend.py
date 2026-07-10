"""AutoGluon adapter — the reference AutoMLBackend implementation.

Consolidates what were training_service.py, timeseries_service.py,
prediction_service.py, and the inline AutoGluon logic in the training/timeseries
routers. Imports AutoGluon at module scope, so this file is only ever imported
inside the AutoGluon worker (via the lazy registry), never in the lean API image.
"""
from __future__ import annotations

import os
import time
import uuid
import base64
import io
from pathlib import Path
from typing import Callable

import pandas as pd
import numpy as np
from autogluon.core.callbacks import AbstractCallback

from app.config import settings
from app.database import SyncSession
from app.models.db_models import Dataset
from app.services.file_service import load_full_data
from app.services.preprocessing_service import (
    load_imputers, transform_imputers, load_excluded_features,
    save_imputers, save_excluded_features,
)
from app.services.automl.base import AutoMLBackend

# This module is imported only inside the AutoGluon worker (via the lazy
# registry), never in the lean API/beat image — so importing AutoGluon at
# module scope here is fine and required (a module-level callback class so
# AutoGluon can pickle it for parallel fitting).


class TrainingProgressCallback(AbstractCallback):
    """Writes Dataset.training_progress as AutoGluon fits each model. AutoGluon
    has no built-in "% complete" (the model count isn't fixed upfront), so
    `percent` is a time-elapsed-vs-time_limit estimate capped below 100 while
    running; `current_model`/`models_done` are exact, from AutoGluon's
    before/after-model-fit hooks. Must be module-level so it is picklable."""

    def __init__(self, dataset_id: str, time_limit: int):
        super().__init__()
        self.dataset_id = dataset_id
        self.time_limit = time_limit
        self.start_time = time.time()
        self.models_done = 0

    def _write(self, current_model: str | None):
        elapsed = time.time() - self.start_time
        percent = min(95.0, (elapsed / self.time_limit) * 100) if self.time_limit else 0.0
        session = SyncSession()
        try:
            ds = session.query(Dataset).filter(Dataset.id == uuid.UUID(self.dataset_id)).first()
            if ds:
                ds.training_progress = {
                    "current_model": current_model,
                    "models_done": self.models_done,
                    "elapsed_seconds": round(elapsed, 1),
                    "time_limit": self.time_limit,
                    "percent": round(percent, 1),
                }
                session.commit()
        except Exception:
            session.rollback()
        finally:
            session.close()

    def before_trainer_fit(self, trainer, **kwargs):
        self.start_time = time.time()
        self._write(current_model=None)

    def _before_model_fit(self, trainer, model, time_limit=None, stack_name="core", level=1, **kwargs):
        self._write(current_model=model.name)
        return False, False

    def _after_model_fit(self, trainer, model_names, stack_name="core", level=1, **kwargs):
        self.models_done = len(trainer.get_model_names())
        self._write(current_model=None)
        return False


def _map_problem_type(problem_type: str, y: pd.Series) -> str:
    if problem_type == "regression":
        return "regression"
    return "binary" if y.nunique() <= 2 else "multiclass"


def _resolve_metric(metric: str, ag_problem_type: str) -> str:
    if metric != "auto":
        return metric
    return "accuracy" if ag_problem_type in ("binary", "multiclass") else "root_mean_squared_error"


# --------------------------------------------------------------------------- #
# Prediction helpers.
# --------------------------------------------------------------------------- #
def _drop_excluded(df: pd.DataFrame, model_path: str) -> pd.DataFrame:
    excluded = [c for c in load_excluded_features(model_path) if c in df.columns]
    return df.drop(columns=excluded) if excluded else df


def _native(v):
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and pd.isna(v):
        return None
    return v


def _rows_from_predictions(X: pd.DataFrame, predictions, probabilities) -> list[dict]:
    results = []
    for i in range(len(X)):
        row = {str(k): _native(v) for k, v in X.iloc[i].to_dict().items()}
        pred = _native(predictions.iloc[i])
        prob_dict = None
        if probabilities is not None:
            prob_dict = {str(k): float(v) for k, v in probabilities.iloc[i].to_dict().items()}
        results.append({"input": row, "prediction": pred, "probability": prob_dict})
    return results


# ONNX/Dockerfile export templates.
_SERVE_PY_TEMPLATE = '''"""Minimal FastAPI server for a model exported from Sight2Insight."""
from fastapi import FastAPI
from pydantic import BaseModel
from autogluon.tabular import TabularPredictor

MODEL_PATH = "/app/model"
MODEL_NAME = {model_name!r}

predictor = TabularPredictor.load(MODEL_PATH, require_version_match=False)

app = FastAPI(title="{model_name} (exported)")


class PredictRequest(BaseModel):
    data: list[dict]


@app.post("/predict")
def predict(body: PredictRequest):
    import pandas as pd
    df = pd.DataFrame(body.data)
    preds = predictor.predict(df, model=MODEL_NAME)
    result = {{"predictions": preds.tolist()}}
    if predictor.problem_type in ("binary", "multiclass"):
        try:
            proba = predictor.predict_proba(df, model=MODEL_NAME)
            result["probabilities"] = proba.to_dict(orient="records")
        except Exception:
            pass
    return result


@app.get("/health")
def health():
    return {{"status": "ok", "model": MODEL_NAME}}
'''

_DOCKERFILE_TEMPLATE = """FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libpq-dev \\
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model/ /app/model/
COPY serve.py /app/serve.py
EXPOSE 8080
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
"""

_REQUIREMENTS_TEMPLATE = "fastapi\nuvicorn[standard]\nautogluon.tabular\npandas\n"

_DOCKER_README_TEMPLATE = """# {model_name} — standalone deployment bundle

Exported from Sight2Insight. Contains the trained model plus a minimal
FastAPI server (`serve.py`) that loads it and exposes `/predict`.

## Build & run

```bash
docker build -t {safe_name}-serve .
docker run -p 8080:8080 {safe_name}-serve
```

## Call it

```bash
curl -X POST http://localhost:8080/predict \\
  -H "Content-Type: application/json" \\
  -d '{{"data": [{{"feature1": 1, "feature2": "a"}}]}}'
```

Field names must match the columns this model was trained on.
"""

_ONNX_README_TEMPLATE = """# {model_name} — ONNX export

Exported from Sight2Insight via AutoGluon's `.compile(compiler="onnx")`.

AutoGluon only supports ONNX conversion for RandomForest, ExtraTrees, and
NeuralNetTorch-family models — if you're reading this, `{model_name}` was one
of those. Load `model.onnx` with any ONNX Runtime (onnxruntime, ONNX.js,
etc.) — column order must match what the model was trained on.
"""


class AutoGluonBackend(AutoMLBackend):
    id = "autogluon"
    display_name = "AutoGluon"
    version = "1.5.0"
    supports_timeseries = True
    supports_onnx = True
    supports_shap = True

    # -------------------------------------------------------------- training
    def run_training(
        self, dataset_id, train_df, val_df, test_df, target, problem_type,
        time_limit=3600, metric="auto", presets="medium_quality",
        hyperparameters=None, imputers=None, excluded_features=None,
    ) -> dict:
        from autogluon.tabular import TabularPredictor
        from autogluon.core.metrics import get_metric

        run_id = str(uuid.uuid4())[:8]
        model_dir = Path(settings.model_dir) / dataset_id / run_id
        model_dir.mkdir(parents=True, exist_ok=True)

        save_imputers(str(model_dir), imputers or {})
        save_excluded_features(str(model_dir), excluded_features or [])

        combined_df = pd.concat([train_df, val_df], ignore_index=True)
        ag_problem_type = _map_problem_type(problem_type, combined_df[target])
        eval_metric = _resolve_metric(metric, ag_problem_type)

        start_time = time.time()
        predictor = TabularPredictor(
            label=target, problem_type=ag_problem_type, path=str(model_dir), eval_metric=eval_metric,
        )
        fit_kwargs = dict(
            train_data=combined_df, time_limit=time_limit, presets=presets, verbosity=0,
            num_cpus=1, callbacks=[TrainingProgressCallback(dataset_id, time_limit)],
        )
        if hyperparameters:
            fit_kwargs["hyperparameters"] = hyperparameters
        predictor.fit(**fit_kwargs)
        training_time = time.time() - start_time

        leaderboard = predictor.leaderboard(test_df, silent=True)
        greater_is_better = bool(get_metric(eval_metric).greater_is_better_internal)
        sign = 1 if greater_is_better else -1

        models = []
        for _, row in leaderboard.iterrows():
            model_metrics, speed_metrics = {}, {}
            for col in leaderboard.columns:
                if col == "model":
                    continue
                val = row[col]
                if isinstance(val, (np.integer,)):
                    val = int(val)
                elif isinstance(val, (np.floating,)):
                    val = float(val) if not np.isnan(val) else None
                elif pd.isna(val):
                    val = None
                if col == "score_val":
                    model_metrics["val_score"] = val * sign if val is not None else val
                elif col == "score_test":
                    model_metrics["test_score"] = val * sign if val is not None else val
                elif col == "pred_time_val":
                    speed_metrics["pred_time_val"] = val
                elif col == "pred_time_test":
                    speed_metrics["pred_time_test"] = val
                elif col == "fit_time":
                    speed_metrics["fit_time"] = val
                elif col == "fit_time_marginal":
                    speed_metrics["fit_time_marginal"] = val
            model_metrics["eval_metric"] = eval_metric
            model_metrics["greater_is_better"] = greater_is_better
            models.append({
                "model_name": row["model"],
                "metrics": model_metrics,
                "speed_metrics": speed_metrics,
                "leaderboard_rank": int(row.name) + 1,
            })

        return {"models": models, "training_time_seconds": training_time, "run_id": run_id}

    def run_timeseries_training(
        self, dataset_id, df, target, timestamp_column, item_id_column,
        forecast_horizon, freq, time_limit=3600, metric="auto", presets="medium_quality",
    ) -> dict:
        from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

        ts_df = _to_ts_dataframe(df, timestamp_column, item_id_column)

        run_id = str(uuid.uuid4())[:8]
        model_dir = Path(settings.model_dir) / dataset_id / run_id
        model_dir.mkdir(parents=True, exist_ok=True)

        eval_metric = None if metric == "auto" else metric
        start_time = time.time()
        predictor = TimeSeriesPredictor(
            target=target, prediction_length=forecast_horizon, freq=freq,
            eval_metric=eval_metric, path=str(model_dir), verbosity=0,
        )
        predictor.fit(ts_df, time_limit=time_limit, presets=presets)
        training_time = time.time() - start_time

        leaderboard = predictor.leaderboard(ts_df)
        resolved_metric = eval_metric or "WQL"
        # Every built-in AutoGluon time-series metric is a loss metric.
        sign = -1
        models = []
        for _, row in leaderboard.iterrows():
            val = row.get("score_val")
            test = row.get("score_test")
            model_metrics = {
                "val_score": (float(val) * sign) if pd.notna(val) else None,
                "test_score": (float(test) * sign) if pd.notna(test) else None,
                "eval_metric": resolved_metric,
                "greater_is_better": False,
            }
            speed_metrics = {}
            for col in ("pred_time_val", "pred_time_test", "fit_time_marginal"):
                v = row.get(col)
                speed_metrics[col] = float(v) if pd.notna(v) else None
            models.append({
                "model_name": row["model"],
                "metrics": model_metrics,
                "speed_metrics": speed_metrics,
                "leaderboard_rank": int(row.name) + 1,
            })
        return {"models": models, "training_time_seconds": training_time, "run_id": run_id}

    # ------------------------------------------------------------- inference
    def predict(self, model_path, data, model_name=None, explain=False) -> list[dict]:
        from autogluon.tabular import TabularPredictor

        predictor = TabularPredictor.load(model_path)
        df = pd.DataFrame(data)
        df = _drop_excluded(df, model_path)
        imputers = load_imputers(model_path)
        if imputers:
            df = transform_imputers(df, imputers)

        # model= pins the specific ensemble member — without it AutoGluon
        # silently uses its own "best" pick regardless of which model was asked for.
        predictions = predictor.predict(df, model=model_name)
        probabilities = None
        if predictor.problem_type in ("binary", "multiclass"):
            try:
                probabilities = predictor.predict_proba(df, model=model_name)
            except Exception:
                probabilities = None
        return _rows_from_predictions(df, predictions, probabilities)

    def predict_over_dataset(self, model_path, df, target_column=None, limit=1000, model_name=None) -> dict:
        from autogluon.tabular import TabularPredictor

        predictor = TabularPredictor.load(model_path)
        X = df.drop(columns=[target_column]) if target_column and target_column in df.columns else df
        X = _drop_excluded(X, model_path)
        if limit:
            X = X.head(limit)
        imputers = load_imputers(model_path)
        if imputers:
            X = transform_imputers(X, imputers)

        predictions = predictor.predict(X, model=model_name)
        probabilities = None
        if predictor.problem_type in ("binary", "multiclass"):
            try:
                probabilities = predictor.predict_proba(X, model=model_name)
            except Exception:
                probabilities = None
        return {"columns": list(X.columns), "rows": _rows_from_predictions(X, predictions, probabilities)}

    def score_to_csv(self, model_path, df, out_path, target_column=None, chunk_size=20000,
                     progress_cb: Callable[[int, int], None] | None = None, model_name=None) -> int:
        from autogluon.tabular import TabularPredictor

        predictor = TabularPredictor.load(model_path)
        X = df.drop(columns=[target_column]) if target_column and target_column in df.columns else df
        X = _drop_excluded(X, model_path)
        imputers = load_imputers(model_path)
        if imputers:
            X = transform_imputers(X, imputers)

        is_classification = predictor.problem_type in ("binary", "multiclass")
        total = len(X)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        header = True
        for start in range(0, total, chunk_size):
            chunk = X.iloc[start:start + chunk_size]
            out = chunk.copy()
            out["prediction"] = predictor.predict(chunk, model=model_name).values
            if is_classification:
                try:
                    proba = predictor.predict_proba(chunk, model=model_name)
                    for c in proba.columns:
                        out[f"proba_{c}"] = proba[c].values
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
        from autogluon.tabular import TabularPredictor
        return TabularPredictor.load(model_path).problem_type

    # ------------------------------------------------- explainability/analysis
    def feature_importance(self, model_path, file_path, target, model_name=None) -> dict:
        from autogluon.tabular import TabularPredictor

        predictor = TabularPredictor.load(model_path)
        if not predictor._learner.is_fit:
            raise ValueError("Model learner not fit")
        df = load_full_data(file_path)
        # Permutation importance needs the label column present to score against.
        if target and target in df.columns:
            df = df[df[target].notna()]
        if df.empty:
            raise ValueError("No rows with a valid target to compute importance")

        importances = predictor.feature_importance(df, silent=True, time_limit=120)
        features = []
        for _, row in importances.iterrows():
            features.append({
                "feature": row.name,
                "importance": float(row["importance"]) if not pd.isna(row["importance"]) else 0,
                "stddev": float(row["stddev"]) if not pd.isna(row["stddev"]) else 0,
                "p_value": float(row["p_value"]) if "p_value" in row and not pd.isna(row["p_value"]) else None,
            })
        features.sort(key=lambda f: abs(f["importance"]), reverse=True)
        return {"features": features[:50]}

    def visualizations(self, model_path, file_path, target, model_name=None) -> dict:
        from autogluon.tabular import TabularPredictor
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

        predictor = TabularPredictor.load(model_path)
        df = load_full_data(file_path)
        if not target or target not in df.columns:
            raise ValueError("Target column not found")

        y_true = df[target]
        y_pred = predictor.predict(df.drop(columns=[target]))
        proba = None
        try:
            proba = predictor.predict_proba(df.drop(columns=[target]))
        except Exception:
            pass

        plots = {}
        unique_labels = sorted(y_true.unique())
        if len(unique_labels) <= 10:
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
                pos_col = [c for c in proba.columns if c != unique_labels[0]][0]
                fpr, tpr, _ = roc_curve(y_true == unique_labels[1], proba[pos_col])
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

        if target and pd.api.types.is_numeric_dtype(df[target]):
            fig, ax = plt.subplots(figsize=(6, 4))
            residuals = y_true.astype(float) - y_pred.astype(float)
            ax.scatter(y_pred.astype(float), residuals, alpha=0.3)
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
        from autogluon.tabular import TabularPredictor
        import shap

        predictor = TabularPredictor.load(model_path)
        df = load_full_data(file_path).head(200)
        X_raw = df.drop(columns=[target]) if target and target in df.columns else df

        X_preprocessed = predictor._learner.transform_features(X_raw)
        X_sample = X_preprocessed.head(min(50, len(X_preprocessed)))
        features_list = list(X_sample.columns)

        shap_values = None
        model_names = [m for m in predictor._trainer.get_model_names() if "Ensemble" not in m]
        for mname in model_names:
            try:
                ag_model = predictor._trainer.load_model(mname)
                if hasattr(ag_model, "model") and hasattr(ag_model.model, "predict"):
                    explainer = shap.TreeExplainer(ag_model.model, feature_names=features_list)
                    shap_values = explainer(X_sample)
                    break
            except Exception:
                continue

        if shap_values is None:
            if predictor.problem_type == "regression":
                pred_fn = predictor.predict
            elif predictor.problem_type == "binary":
                pred_fn = lambda X: predictor.predict_proba(X).iloc[:, 1]
            else:
                pred_fn = lambda X: predictor.predict_proba(X).values
            n_evals = min(20 * len(features_list) + 1, 300)
            explainer = shap.PermutationExplainer(pred_fn, X_sample, max_evals=n_evals)
            shap_values = explainer(X_sample, max_evals=n_evals)

        samples = []
        for i in range(min(10, len(X_sample))):
            sample_vals = {}
            for j, f in enumerate(features_list):
                sv = float(shap_values.values[i, j])
                sample_vals[f] = 0.0 if np.isnan(sv) or np.isinf(sv) else sv
            bv = float(shap_values.base_values[i]) if hasattr(shap_values, "base_values") and shap_values.base_values is not None else 0.0
            bv = 0.0 if np.isnan(bv) or np.isinf(bv) else bv
            pred = float(predictor.predict(X_raw.iloc[[i]]).iloc[0])
            pred = 0.0 if np.isnan(pred) or np.isinf(pred) else pred
            feat_dict = {}
            for k, v in X_sample.iloc[i].items():
                fv = v.item() if hasattr(v, "item") else v
                fv = float(fv) if not isinstance(fv, (str, int, float, type(None))) else fv
                if isinstance(fv, float) and (np.isnan(fv) or np.isinf(fv)):
                    fv = 0.0
                feat_dict[k] = fv
            samples.append({"features": feat_dict, "shap_values": sample_vals, "base_value": bv, "prediction": pred})

        mean_shap = {}
        for j, f in enumerate(features_list):
            vals = [float(v) for v in shap_values.values[:, j]]
            mav = float(np.mean(np.abs(vals)))
            mean_shap[f] = 0.0 if np.isnan(mav) or np.isinf(mav) else mav

        return {
            "features": features_list,
            "mean_abs_shap": [{"feature": k, "value": v} for k, v in sorted(mean_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:30]],
            "samples": samples,
        }

    # ---------------------------------------------------------------- export
    def serving_export_files(self, model_name, model_path=None) -> dict:
        safe_name = model_name.replace("/", "_")
        return {
            "serve.py": _SERVE_PY_TEMPLATE.format(model_name=model_name),
            "Dockerfile": _DOCKERFILE_TEMPLATE,
            "requirements.txt": _REQUIREMENTS_TEMPLATE,
            "README.md": _DOCKER_README_TEMPLATE.format(model_name=model_name, safe_name=safe_name.lower()),
        }

    def export_onnx(self, model_path, model_name, out_dir) -> dict:
        from autogluon.tabular import TabularPredictor

        predictor = TabularPredictor.load(model_path)
        if model_name not in predictor.model_names():
            raise ValueError(f"'{model_name}' is not a model in this training run")

        try:
            predictor.compile(
                models=[model_name], with_ancestors=False,
                compiler_configs={model_name: {"compiler": "onnx"}},
            )
        except Exception:
            pass  # AutoGluon usually no-ops rather than raising; disk check below is authoritative.

        onnx_files = list(Path(model_path, "models", model_name).rglob("*.onnx"))
        if not onnx_files:
            raise ValueError(
                f"ONNX export isn't supported for '{model_name}'. AutoGluon only converts "
                "RandomForest, ExtraTrees, and NeuralNetTorch models to ONNX — tree-boosting "
                "models (CatBoost/LightGBM/XGBoost) and ensembles (WeightedEnsemble) aren't "
                "supported. Try the Dockerfile or AutoGluon bundle export instead."
            )

        os.makedirs(out_dir, exist_ok=True)
        import shutil
        names = []
        for f in onnx_files:
            shutil.copy(f, out_dir)
            names.append(os.path.basename(f))
        with open(os.path.join(out_dir, "README.md"), "w") as fh:
            fh.write(_ONNX_README_TEMPLATE.format(model_name=model_name))
        return {"files": names + ["README.md"]}

    # -------------------------------------------------------------- forecast
    def forecast(self, model_path, file_path, timeseries_config, model_name=None) -> dict:
        from autogluon.timeseries import TimeSeriesPredictor

        cfg = timeseries_config
        df = load_full_data(file_path)
        ts_df = _to_ts_dataframe(df, cfg["timestamp_column"], cfg.get("item_id_column"))

        predictor = TimeSeriesPredictor.load(model_path)
        forecast = predictor.predict(ts_df, model=model_name)

        # Discover the target column name from the predictor.
        target_column = predictor.target

        history_points = 60
        historical: dict = {}
        for item_id in ts_df.item_ids:
            series = ts_df.loc[item_id].tail(history_points)
            historical[str(item_id)] = {
                "timestamps": [t.isoformat() for t in series.index],
                "values": [float(v) if pd.notna(v) else None for v in series[target_column]],
            }

        forecasts: dict = {}
        for item_id in forecast.item_ids:
            series = forecast.loc[item_id]
            entry = {
                "timestamps": [t.isoformat() for t in series.index],
                "mean": [float(v) for v in series["mean"]],
            }
            if "0.1" in series.columns and "0.9" in series.columns:
                entry["low"] = [float(v) for v in series["0.1"]]
                entry["high"] = [float(v) for v in series["0.9"]]
            forecasts[str(item_id)] = entry

        return {
            "model_name": model_name,
            "target_column": target_column,
            "item_ids": [str(i) for i in ts_df.item_ids],
            "historical": historical,
            "forecasts": forecasts,
        }


def _to_ts_dataframe(df: pd.DataFrame, timestamp_column: str, item_id_column: str | None):
    """Build an AutoGluon TimeSeriesDataFrame; single-series data gets a
    synthesized constant item id so the multi-series API applies uniformly."""
    from autogluon.timeseries import TimeSeriesDataFrame

    df = df.copy()
    if not item_id_column:
        df["__item_id__"] = "series_1"
        item_id_column = "__item_id__"
    df[timestamp_column] = pd.to_datetime(df[timestamp_column])
    df = df.sort_values([item_id_column, timestamp_column]).reset_index(drop=True)
    return TimeSeriesDataFrame.from_data_frame(df, id_column=item_id_column, timestamp_column=timestamp_column)
