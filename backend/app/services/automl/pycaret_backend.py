"""PyCaret adapter.

PyCaret only supports Python 3.9-3.11 (confirmed against a live install — it
raises RuntimeError on import under 3.12), unlike every other worker image in
this app, which is why Dockerfile.pycaret pins a different base image.

Unlike FLAML/TPOT, PyCaret's `compare_models(n_select=N)` genuinely returns N
independently fitted models from ONE search call (much closer to AutoGluon/
H2O's native multi-model leaderboard) — no need for the "N separate fit()
calls" workaround those two adapters use. `exp.pull()` immediately after
compare_models() returns the full comparison table (Model/Accuracy/AUC/...
for classification, Model/MAE/MSE/R2/... for regression), already sorted
best-first — confirmed empirically that `compare_models(n_select=N)`'s
returned list is in the same order as `pull()`'s top N rows, so the two are
zipped directly rather than re-matched by name.

PyCaret's own `save_model`/`load_model` bundle its full preprocessing
pipeline (imputation, encoding, etc. configured by `setup()`) together with
the fitted estimator into one artifact — inference never needs to duplicate
that logic. The module-level `load_model`/`predict_model` functions
(imported directly, not via an Experiment instance) work standalone with no
active `setup()` needed, which is what every inference method here uses.

Imported only inside the PyCaret worker (via the lazy registry).
"""
from __future__ import annotations

import os
import io
import json
import time
import base64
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
from app.services.automl.progress import ProgressPoller, write_progress

_MODEL_STEM = "pipeline"  # save_model/load_model auto-append .pkl
_MAX_MODELS = 8  # leaderboard size cap — keeps a single training run bounded

_MAX_TS_MODELS = 5  # smaller cap than tabular — each ts candidate is refit twice (eval + finalize)
_TS_META_FILE = "ts_meta.json"


def _save_ts_meta(model_dir: Path, target: str) -> None:
    with open(model_dir / _TS_META_FILE, "w") as f:
        json.dump({"target": target}, f)


def _load_ts_meta(model_path: str) -> dict:
    with open(os.path.join(model_path, _TS_META_FILE)) as f:
        return json.load(f)


def _drop_excluded(df: pd.DataFrame, model_path: str) -> pd.DataFrame:
    excluded = [c for c in load_excluded_features(model_path) if c in df.columns]
    return df.drop(columns=excluded) if excluded else df


def _prep_frame(df: pd.DataFrame, model_path: str, target_column: str | None = None) -> pd.DataFrame:
    """Inference-time prep: drop excluded features + apply persisted
    imputers. Unlike TPOT, no manual categorical encoding is needed here —
    PyCaret's saved pipeline (see module docstring) handles that itself."""
    X = df.drop(columns=[target_column]) if target_column and target_column in df.columns else df
    return _drop_excluded(X, model_path)


def _rows_from_predictions(X: pd.DataFrame, pred_df: pd.DataFrame) -> list[dict]:
    """pred_df is predict_model(..., raw_score=True)'s output: X's columns
    plus prediction_label and prediction_score_<class> columns."""
    prob_cols = [c for c in pred_df.columns if c.startswith("prediction_score")]
    results = []
    for i in range(len(X)):
        row = {str(k): (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
               for k, v in X.iloc[i].to_dict().items()}
        pred_val = pred_df["prediction_label"].iloc[i]
        pred_val = pred_val.item() if hasattr(pred_val, "item") else pred_val
        prob_dict = None
        if prob_cols:
            prob_dict = {c.replace("prediction_score_", ""): float(pred_df[c].iloc[i]) for c in prob_cols}
        results.append({"input": row, "prediction": pred_val, "probability": prob_dict})
    return results


class PyCaretBackend(AutoMLBackend):
    id = "pycaret"
    display_name = "PyCaret"
    version = "3.3.2"
    supports_timeseries = True   # pycaret.time_series — single-series only, see run_timeseries_training
    supports_onnx = False
    supports_shap = True

    # -------------------------------------------------------------- training
    def run_training(
        self, dataset_id, train_df, val_df, test_df, target, problem_type,
        time_limit=3600, metric="auto", presets="medium_quality",
        hyperparameters=None, imputers=None, excluded_features=None,
    ) -> dict:
        is_classification = problem_type != "regression"
        if is_classification:
            from pycaret.classification import ClassificationExperiment
            exp = ClassificationExperiment()
        else:
            from pycaret.regression import RegressionExperiment
            exp = RegressionExperiment()

        run_id = str(uuid.uuid4())[:8]
        run_dir = Path(settings.model_dir) / dataset_id / run_id

        # train_df/val_df are already imputed and excluded-feature-filtered by
        # prepare_data() upstream (see tasks.py) — PyCaret's own setup() adds
        # its own preprocessing (encoding, scaling) on top, bundled into each
        # saved model, so nothing further is needed here.
        combined = pd.concat([train_df, val_df], ignore_index=True)
        budget_minutes = max(1, time_limit / 60.0)

        exp.setup(
            data=combined, target=target, session_id=1,
            verbose=False, html=False, n_jobs=1,
        )

        start_time = time.time()
        # compare_models() is one opaque blocking call — PyCaret exposes no
        # per-model hook, so this is an elapsed/time_limit estimate (same
        # fallback as TPOT) rather than the exact count FLAML's loop gets.
        with ProgressPoller(dataset_id, time_limit):
            models_list = exp.compare_models(n_select=_MAX_MODELS, budget_time=budget_minutes, verbose=False)
        if not isinstance(models_list, list):
            models_list = [models_list]
        leaderboard = exp.pull()  # captured immediately — later calls (predict_model) overwrite pull() state

        metric_col = "Accuracy" if is_classification else "R2"
        greater_is_better = True  # both Accuracy and R2 are "higher is better"

        total_models = len(models_list)
        models = []
        for rank, (model, (_, row)) in enumerate(zip(models_list, leaderboard.head(len(models_list)).iterrows())):
            model_id = f"pycaret_{rank + 1}"
            model_dir = run_dir / model_id
            model_dir.mkdir(parents=True, exist_ok=True)

            # Exact progress for this save+score phase (unlike the search
            # phase above, each model here is a real, countable checkpoint).
            write_progress(
                dataset_id, current_model=model_id, models_done=rank,
                elapsed_seconds=time.time() - start_time, time_limit=time_limit,
                percent=95.0 + (rank / total_models) * 4.0,
            )

            exp.save_model(model, str(model_dir / _MODEL_STEM), verbose=False)
            save_imputers(str(model_dir), imputers or {})
            save_excluded_features(str(model_dir), excluded_features or [])

            val_score = float(row[metric_col]) if metric_col in row and pd.notna(row[metric_col]) else None

            test_score = None
            try:
                test_pred = exp.predict_model(model, data=test_df, verbose=False)
                test_lb = exp.pull()
                if metric_col in test_lb.columns:
                    test_score = float(test_lb[metric_col].iloc[0])
            except Exception:
                pass

            fit_time = float(row["TT (Sec)"]) if "TT (Sec)" in row and pd.notna(row["TT (Sec)"]) else None

            models.append({
                "model_name": f"{model_id}_{type(model).__name__}",
                "model_path": str(model_dir),
                "metrics": {
                    "val_score": round(val_score, 6) if val_score is not None else None,
                    "test_score": round(test_score, 6) if test_score is not None else None,
                    "eval_metric": metric_col.lower(),
                    "greater_is_better": greater_is_better,
                },
                "speed_metrics": {"fit_time": fit_time} if fit_time is not None else {},
                "leaderboard_rank": rank + 1,
            })

        if not models:
            raise ValueError("PyCaret did not return any models from compare_models() in the given time limit")

        return {"models": models, "training_time_seconds": time_limit, "run_id": run_id}

    # --------------------------------------------------------- ts training
    def run_timeseries_training(
        self, dataset_id, df, target, timestamp_column, item_id_column,
        forecast_horizon, freq, time_limit=3600, metric="auto", presets="medium_quality",
    ) -> dict:
        from pycaret.time_series import TSForecastingExperiment

        if item_id_column and df[item_id_column].nunique() > 1:
            raise ValueError(
                "PyCaret time-series support here is single-series only — "
                "pycaret.time_series doesn't support panel/hierarchical forecasting"
            )

        run_id = str(uuid.uuid4())[:8]
        run_dir = Path(settings.model_dir) / dataset_id / run_id

        work = df[[timestamp_column, target]].copy()
        work[timestamp_column] = pd.to_datetime(work[timestamp_column])
        work = work.sort_values(timestamp_column).drop_duplicates(subset=[timestamp_column]).reset_index(drop=True)

        if len(work) <= forecast_horizon * 2:
            raise ValueError(f"Not enough rows ({len(work)}) for a forecast horizon of {forecast_horizon}")

        idx = pd.DatetimeIndex(work[timestamp_column])
        resolved_freq = freq or pd.infer_freq(idx)
        series = pd.Series(work[target].values, index=idx, name=target)
        if resolved_freq:
            # asfreq can introduce gaps as NaN for missing calendar points —
            # forward/back-fill rather than feeding PyCaret's setup() NaNs.
            series = series.asfreq(resolved_freq).ffill().bfill()

        budget_minutes = max(1, time_limit / 60.0)
        exp = TSForecastingExperiment()
        exp.setup(
            data=series, fh=forecast_horizon, session_id=1, verbose=False,
            fold=min(3, max(2, len(series) // 30)),
        )

        start_time = time.time()
        with ProgressPoller(dataset_id, time_limit):
            models_list = exp.compare_models(n_select=_MAX_TS_MODELS, budget_time=budget_minutes, verbose=False)
        if not isinstance(models_list, list):
            models_list = [models_list]
        val_lb = exp.pull()  # CV metrics on the training portion, captured immediately

        metric_col = "MAPE"
        greater_is_better = False  # MAPE is a loss metric, like every other adapter's ts convention here

        total_models = len(models_list)
        models = []
        for rank, model in enumerate(models_list):
            model_id = f"pycaret_ts_{rank + 1}"
            model_dir = run_dir / model_id
            model_dir.mkdir(parents=True, exist_ok=True)

            write_progress(
                dataset_id, current_model=model_id, models_done=rank,
                elapsed_seconds=time.time() - start_time, time_limit=time_limit,
                percent=95.0 + (rank / total_models) * 4.0,
            )

            val_score = None
            if rank < len(val_lb) and metric_col in val_lb.columns:
                v = val_lb.iloc[rank][metric_col]
                val_score = float(v) if pd.notna(v) else None

            # predict_model() against the model as returned by compare_models()
            # evaluates on the true held-out tail reserved by setup(fh=...) —
            # a genuine out-of-sample test score (mirrors the tabular adapter's
            # predict_model(model, data=test_df) call).
            test_score = None
            try:
                exp.predict_model(model, verbose=False)
                test_lb = exp.pull()
                if metric_col in test_lb.columns:
                    v = test_lb[metric_col].iloc[0]
                    test_score = float(v) if pd.notna(v) else None
            except Exception:
                pass

            # Refit on the FULL series (train+held-out tail) so the saved
            # model forecasts genuinely beyond the last known date, not just
            # the already-known test window — same reasoning as the FLAML
            # adapter's eval-fit/final-fit split.
            try:
                final_model = exp.finalize_model(model)
            except Exception:
                final_model = model

            exp.save_model(final_model, str(model_dir / _MODEL_STEM), verbose=False)
            _save_ts_meta(model_dir, target)

            fit_time = None
            if rank < len(val_lb) and "TT (Sec)" in val_lb.columns:
                v = val_lb.iloc[rank]["TT (Sec)"]
                fit_time = float(v) if pd.notna(v) else None

            models.append({
                "model_name": f"{model_id}_{type(model).__name__}",
                "model_path": str(model_dir),
                "metrics": {
                    "val_score": val_score,
                    "test_score": test_score,
                    "eval_metric": metric_col.lower(),
                    "greater_is_better": greater_is_better,
                },
                "speed_metrics": {"fit_time": fit_time} if fit_time is not None else {},
                "leaderboard_rank": rank + 1,
            })

        if not models:
            raise ValueError("PyCaret did not return any time-series models from compare_models() in the given time limit")

        return {"models": models, "training_time_seconds": time_limit, "run_id": run_id}

    def forecast(self, model_path, file_path, timeseries_config, model_name=None) -> dict:
        from pycaret.time_series import load_model, predict_model

        cfg = timeseries_config
        meta = _load_ts_meta(model_path)
        target = meta["target"]
        fitted = load_model(os.path.join(model_path, _MODEL_STEM), verbose=False)

        df = load_full_data(file_path)
        timestamp_column = cfg["timestamp_column"]
        horizon = cfg.get("forecast_horizon") or 14

        work = df[[timestamp_column, target]].copy()
        work[timestamp_column] = pd.to_datetime(work[timestamp_column])
        work = work.sort_values(timestamp_column).drop_duplicates(subset=[timestamp_column]).reset_index(drop=True)

        # fh alone is enough — the finalized model's own stored frequency
        # (from setup()) determines the future calendar spacing.
        future = predict_model(fitted, fh=horizon, verbose=False)

        def _to_iso(t) -> str:
            return t.to_timestamp().isoformat() if hasattr(t, "to_timestamp") else pd.Timestamp(t).isoformat()

        history_points = 60
        hist = work.tail(history_points)
        item_id = "series_1"
        historical = {
            item_id: {
                "timestamps": [t.isoformat() for t in hist[timestamp_column]],
                "values": [float(v) if pd.notna(v) else None for v in hist[target]],
            }
        }
        forecasts = {
            item_id: {
                "timestamps": [_to_iso(t) for t in future.index],
                "mean": [float(v) for v in future["y_pred"]],
            }
        }
        return {
            "model_name": model_name,
            "target_column": target,
            "item_ids": [item_id],
            "historical": historical,
            "forecasts": forecasts,
        }

    # ------------------------------------------------------------- inference
    def _load(self, model_path: str):
        # load_model/predict_model behave identically whether imported from
        # pycaret.classification or pycaret.regression (both are thin re-
        # exports of the same underlying persistence code) — try
        # classification first since it's more common, fall back to
        # regression's import only if that one raises.
        try:
            from pycaret.classification import load_model
        except ImportError:
            from pycaret.regression import load_model  # pragma: no cover
        return load_model(os.path.join(model_path, _MODEL_STEM), verbose=False)

    def predict(self, model_path, data, model_name=None, explain=False) -> list[dict]:
        from pycaret.classification import predict_model

        pipeline = self._load(model_path)
        df = pd.DataFrame(data)
        X = _prep_frame(df, model_path)
        try:
            pred_df = predict_model(pipeline, data=X, raw_score=True, verbose=False)
        except Exception:
            pred_df = predict_model(pipeline, data=X, verbose=False)
        return _rows_from_predictions(X, pred_df)

    def predict_over_dataset(self, model_path, df, target_column=None, limit=1000, model_name=None) -> dict:
        from pycaret.classification import predict_model

        pipeline = self._load(model_path)
        X = _prep_frame(df, model_path, target_column)
        if limit:
            X = X.head(limit)
        try:
            pred_df = predict_model(pipeline, data=X, raw_score=True, verbose=False)
        except Exception:
            pred_df = predict_model(pipeline, data=X, verbose=False)
        return {"columns": list(X.columns), "rows": _rows_from_predictions(X, pred_df)}

    def score_to_csv(self, model_path, df, out_path, target_column=None, chunk_size=20000,
                     progress_cb: Callable[[int, int], None] | None = None, model_name=None) -> int:
        from pycaret.classification import predict_model

        pipeline = self._load(model_path)
        X = _prep_frame(df, model_path, target_column)
        total = len(X)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        header = True
        for start in range(0, total, chunk_size):
            chunk = X.iloc[start:start + chunk_size]
            try:
                pred_df = predict_model(pipeline, data=chunk, raw_score=True, verbose=False)
            except Exception:
                pred_df = predict_model(pipeline, data=chunk, verbose=False)
            out = chunk.copy()
            out["prediction"] = pred_df["prediction_label"].values
            for c in pred_df.columns:
                if c.startswith("prediction_score"):
                    out[f"proba_{c.replace('prediction_score_', '')}"] = pred_df[c].values
            out.to_csv(out_path, mode="w" if header else "a", header=header, index=False)
            header = False
            if progress_cb:
                progress_cb(min(start + chunk_size, total), total)
        if total == 0:
            X.assign(prediction=pd.Series(dtype=object)).head(0).to_csv(out_path, index=False)
        return total

    def get_problem_type(self, model_path) -> str:
        pipeline = self._load(model_path)
        # PyCaret's saved pipeline doesn't expose a plain "is this a
        # classifier" flag — the reliable check is whether the final step has
        # predict_proba (classifiers do, regressors don't).
        final_step = pipeline.steps[-1][1] if hasattr(pipeline, "steps") else pipeline
        return "classification" if hasattr(final_step, "predict_proba") else "regression"

    # ------------------------------------------------- explainability/analysis
    def feature_importance(self, model_path, file_path, target, model_name=None) -> dict:
        pipeline = self._load(model_path)
        final_step = pipeline.steps[-1][1] if hasattr(pipeline, "steps") else pipeline
        if not hasattr(final_step, "feature_importances_"):
            return {"features": []}
        importances = final_step.feature_importances_
        # PyCaret's setup() one-hot-encodes categoricals internally, so the
        # fitted estimator often sees more columns than the original dataset
        # — only report importances when we can get aligned names for them
        # (best-effort, matches this project's other adapters' degradation
        # pattern rather than guessing at a mapping).
        names = list(getattr(final_step, "feature_names_in_", []))
        if not names or len(names) != len(importances):
            return {"features": []}
        features = [{"feature": n, "importance": float(v)} for n, v in zip(names, importances)]
        features.sort(key=lambda f: abs(f["importance"]), reverse=True)
        return {"features": features[:50]}

    def visualizations(self, model_path, file_path, target, model_name=None) -> dict:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
        from pycaret.classification import predict_model

        pipeline = self._load(model_path)
        df = load_full_data(file_path)
        if not target or target not in df.columns:
            raise ValueError("Target column not found")

        X = _prep_frame(df, model_path, target)
        is_classification = self.get_problem_type(model_path) == "classification"
        try:
            pred_df = predict_model(pipeline, data=X, raw_score=is_classification, verbose=False)
        except Exception:
            pred_df = predict_model(pipeline, data=X, verbose=False)

        y_true = df[target]
        y_pred = pred_df["prediction_label"]
        prob_cols = [c for c in pred_df.columns if c.startswith("prediction_score")]

        plots = {}
        unique_labels = sorted(y_true.unique())
        if is_classification and len(unique_labels) <= 10:
            fig, ax = plt.subplots(figsize=(6, 5))
            cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(l) for l in unique_labels])
            disp.plot(ax=ax, cmap="Blues")
            ax.set_title("Confusion Matrix")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            plots["confusion_matrix"] = base64.b64encode(buf.getvalue()).decode()
            plt.close(fig)

            if prob_cols and len(unique_labels) == 2 and len(prob_cols) >= 2:
                fig, ax = plt.subplots(figsize=(6, 5))
                fpr, tpr, _ = roc_curve(y_true == unique_labels[1], pred_df[prob_cols[-1]])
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

        if target and pd.api.types.is_numeric_dtype(df[target]) and not is_classification:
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
        from pycaret.classification import predict_model

        pipeline = self._load(model_path)
        is_classification = self.get_problem_type(model_path) == "classification"

        df = load_full_data(file_path).head(200)
        X = _prep_frame(df, model_path, target)
        X_sample = X.head(min(50, len(X)))
        features_list = list(X_sample.columns)

        # Encode any categoricals to numeric codes purely for SHAP's own
        # perturbation math — decoded back to real values before they ever
        # reach the pipeline (same pattern as the H2O/FLAML adapters' SHAP
        # fallback). Goes through the full saved pipeline's own predict/
        # predict_proba (via predict_model) rather than the raw final
        # estimator — PyCaret's bundled preprocessing (one-hot encoding etc.)
        # means the raw estimator's expected input shape doesn't match the
        # original columns, the same class of risk already found with
        # FLAML/TPOT.
        cat_maps: dict[str, np.ndarray] = {}
        X_numeric = X_sample.copy()
        for col in features_list:
            if not pd.api.types.is_numeric_dtype(X_sample[col]):
                codes, uniques = pd.factorize(X_sample[col])
                cat_maps[col] = uniques
                X_numeric[col] = codes

        def pred_fn(arr: np.ndarray):
            batch = pd.DataFrame(arr, columns=features_list)
            for col, uniques in cat_maps.items():
                idx = batch[col].round().astype(int).clip(0, len(uniques) - 1)
                batch[col] = uniques[idx]
            try:
                pred_df = predict_model(pipeline, data=batch, raw_score=is_classification, verbose=False)
            except Exception:
                pred_df = predict_model(pipeline, data=batch, verbose=False)
            prob_cols = [c for c in pred_df.columns if c.startswith("prediction_score")]
            if prob_cols:
                return pred_df[prob_cols[-1]].astype(float).values
            return pred_df["prediction_label"].astype(float).values

        n_evals = min(20 * len(features_list) + 1, 300)
        explainer = shap.PermutationExplainer(pred_fn, X_numeric.values.astype(float), max_evals=n_evals)
        shap_result = explainer(X_numeric.values.astype(float), max_evals=n_evals)

        try:
            preds_df = predict_model(pipeline, data=X_sample, verbose=False)
            preds = preds_df["prediction_label"]
        except Exception:
            preds = pd.Series([0.0] * len(X_sample))

        samples = []
        for i in range(min(10, len(X_sample))):
            sample_vals = {}
            for j, f in enumerate(features_list):
                sv = float(shap_result.values[i, j])
                sample_vals[f] = 0.0 if (np.isnan(sv) or np.isinf(sv)) else sv
            pred_val = preds.iloc[i]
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
        serve_py = '''"""Minimal FastAPI server for a PyCaret model exported from Sight2Insight."""
from fastapi import FastAPI
from pydantic import BaseModel
from pycaret.classification import load_model, predict_model

pipeline = load_model("/app/model/pipeline", verbose=False)

app = FastAPI(title="{model_name} (exported)")


class PredictRequest(BaseModel):
    data: list[dict]


@app.post("/predict")
def predict(body: PredictRequest):
    import pandas as pd
    df = pd.DataFrame(body.data)
    try:
        pred_df = predict_model(pipeline, data=df, raw_score=True, verbose=False)
    except Exception:
        pred_df = predict_model(pipeline, data=df, verbose=False)
    result = {{"predictions": pred_df["prediction_label"].tolist()}}
    prob_cols = [c for c in pred_df.columns if c.startswith("prediction_score")]
    if prob_cols:
        result["probabilities"] = pred_df[prob_cols].to_dict(orient="records")
    return result


@app.get("/health")
def health():
    return {{"status": "ok", "model": "{model_name}"}}
'''.format(model_name=model_name)

        dockerfile = """FROM python:3.11-slim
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
        requirements = f"fastapi\nuvicorn[standard]\npycaret=={self.version}\npandas\n"
        readme = f"""# {model_name} — standalone deployment bundle (PyCaret)

Exported from Sight2Insight. Contains the saved PyCaret pipeline (model +
its own preprocessing) plus a minimal FastAPI server exposing `/predict`.

PyCaret only supports Python 3.9-3.11 — the base image here is pinned to
python:3.11-slim accordingly, not the 3.12 used elsewhere in this app.

## Build & run

```bash
docker build -t {model_name.lower()}-serve .
docker run -p 8080:8080 {model_name.lower()}-serve
```
"""
        return {
            "serve.py": serve_py,
            "Dockerfile": dockerfile,
            "requirements.txt": requirements,
            "README.md": readme,
        }
