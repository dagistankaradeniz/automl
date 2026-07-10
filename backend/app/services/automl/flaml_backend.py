"""FLAML adapter.

Unlike AutoGluon/H2O, a single `flaml.AutoML().fit()` call keeps only ONE
fitted model (`automl.model`) — `best_config_per_estimator` gives configs and
losses for every estimator type it tried, but not fitted models for each.
To produce a real, independently-usable leaderboard (not just one champion),
this adapter runs one separate `AutoML().fit(..., estimator_list=[name])`
call per candidate estimator, splitting the time budget across them. Each
therefore gets its OWN saved artifact — same "every model is its own
directory" convention as the H2O adapter (see model_path handling in
run_training and tasks.py's fallback-to-shared-path default).

Candidate estimators are restricted to the tree-based family (lgbm, rf,
xgboost, extra_tree) rather than FLAML's full default list — this keeps every
leaderboard entry SHAP-TreeExplainer-compatible (fast, exact) and ONNX-export
feasible in a future phase, at the cost of not exploring FLAML's linear
estimators (sgd, lrl1), which are rarely competitive in practice anyway.

FLAML always frames its search as loss MINIMIZATION — even "higher is
better" metrics like accuracy/roc_auc/r2 are reported as `1 - metric`
internally. `flaml.automl.ml.is_min_metric()` is FLAML's own public helper
for telling the two families apart; used here the same way AutoGluon's
`get_metric().greater_is_better_internal` is used in the AutoGluon adapter.

Imported only inside the FLAML worker (via the lazy registry).
"""
from __future__ import annotations

import os
import io
import json
import time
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
from app.services.automl.progress import write_progress

# Restricted to tree-based estimators — see module docstring.
_CANDIDATES = ["lgbm", "xgboost", "rf", "extra_tree"]
_MODEL_FILE = "automl.pkl"

# Same tree-based restriction for time-series (flaml.AutoML task="ts_forecast")
# — confirmed empirically against the installed flaml==2.6.0 that these four
# fit without extra deps (arima/sarimax/holt-winters need statsmodels; tft
# needs pytorch-forecasting — neither installed here, keeping the image lean).
_TS_CANDIDATES = ["lgbm", "xgboost", "rf", "extra_tree"]
_TS_META_FILE = "ts_meta.json"


def _save_ts_meta(model_dir: Path, target: str) -> None:
    with open(model_dir / _TS_META_FILE, "w") as f:
        json.dump({"target": target}, f)


def _load_ts_meta(model_path: str) -> dict:
    with open(os.path.join(model_path, _TS_META_FILE)) as f:
        return json.load(f)


def _future_timestamps(ts: pd.Series, horizon: int, freq: str | None) -> list:
    """ts is sorted, deduplicated timestamps. Prefers an explicit/inferred
    pandas freq (regular calendar spacing); falls back to the median gap
    between observed points for irregular series."""
    last = ts.iloc[-1]
    resolved = freq or pd.infer_freq(ts)
    if resolved:
        return list(pd.date_range(last, periods=horizon + 1, freq=resolved)[1:])
    delta = ts.diff().median()
    return [last + delta * (i + 1) for i in range(horizon)]


def _default_metric(problem_type: str, y: pd.Series) -> str:
    """Mirrors FLAML's own generic_task.py default_metric() resolution, since
    the resolved name isn't exposed on the AutoML object after fit."""
    if problem_type == "regression":
        return "r2"
    return "roc_auc" if y.nunique() <= 2 else "log_loss"


def _drop_excluded(df: pd.DataFrame, model_path: str) -> pd.DataFrame:
    excluded = [c for c in load_excluded_features(model_path) if c in df.columns]
    return df.drop(columns=excluded) if excluded else df


def _categorize(X: pd.DataFrame) -> pd.DataFrame:
    """FLAML's tree estimators expect explicit pandas 'category' dtype for
    categorical columns (confirmed against the real library) — plain object
    dtype either raises or gets silently mishandled depending on estimator."""
    X = X.copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category")
    return X


def _prep_frame(df: pd.DataFrame, model_path: str, target_column: str | None = None) -> pd.DataFrame:
    X = df.drop(columns=[target_column]) if target_column and target_column in df.columns else df
    X = _drop_excluded(X, model_path)
    imputers = load_imputers(model_path)
    if imputers:
        X = transform_imputers(X, imputers)
    return _categorize(X)


def _save(automl, model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / _MODEL_FILE, "wb") as f:
        pickle.dump(automl, f)


def _load_automl(model_path: str):
    with open(os.path.join(model_path, _MODEL_FILE), "rb") as f:
        return pickle.load(f)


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


class FLAMLBackend(AutoMLBackend):
    id = "flaml"
    display_name = "FLAML"
    version = "2.6.0"
    supports_timeseries = True   # flaml.AutoML(task="ts_forecast") — single-series only, see run_timeseries_training
    supports_onnx = False        # xgboost/lgbm need onnxmltools converters, not yet wired
    supports_shap = True

    # -------------------------------------------------------------- training
    def run_training(
        self, dataset_id, train_df, val_df, test_df, target, problem_type,
        time_limit=3600, metric="auto", presets="medium_quality",
        hyperparameters=None, imputers=None, excluded_features=None,
    ) -> dict:
        from flaml import AutoML
        from flaml.automl.ml import sklearn_metric_loss_score
        try:
            from flaml.automl.ml import is_min_metric
        except ImportError:
            is_min_metric = lambda name: name in ("rmse", "mae", "mse", "log_loss", "mape")

        run_id = str(uuid.uuid4())[:8]
        run_dir = Path(settings.model_dir) / dataset_id / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        combined = pd.concat([train_df, val_df], ignore_index=True)
        y_train = combined[target]
        X_train = _categorize(combined.drop(columns=[target]))
        X_test = _categorize(test_df.drop(columns=[target]))
        y_test = test_df[target]

        resolved_metric = _default_metric(problem_type, y_train) if metric == "auto" else metric
        greater_is_better = not is_min_metric(resolved_metric)
        # "presets"/"hyperparameters" are AutoGluon vocabulary with no direct
        # FLAML analog (FLAML's own knob is time_budget, already time_limit).
        per_est_budget = max(5, time_limit // len(_CANDIDATES))
        start_time = time.time()
        total_candidates = len(_CANDIDATES)

        models = []
        for rank, est in enumerate(_CANDIDATES):
            # Count-based, not elapsed-based: FLAML fits one candidate at a
            # time, so "which candidate we're on" is an exact signal, not an
            # estimate (unlike H2O/PyCaret/TPOT's single opaque search call).
            write_progress(
                dataset_id, current_model=est, models_done=rank,
                elapsed_seconds=time.time() - start_time, time_limit=time_limit,
                percent=(rank / total_candidates) * 100,
            )
            try:
                automl = AutoML()
                automl.fit(
                    X_train=X_train, y_train=y_train, task=problem_type,
                    time_budget=per_est_budget, metric=resolved_metric,
                    estimator_list=[est], verbose=0,
                )
            except Exception:
                continue  # this estimator isn't viable for this data/task — skip it

            val_loss = automl.best_loss
            val_score = (1.0 - val_loss) if greater_is_better else val_loss

            try:
                test_pred = automl.predict(X_test)
                test_loss = sklearn_metric_loss_score(resolved_metric, y_predict=test_pred, y_true=y_test)
                test_score = (1.0 - test_loss) if greater_is_better else test_loss
            except Exception:
                test_score = None

            model_dir = run_dir / est
            _save(automl, model_dir)
            save_imputers(str(model_dir), imputers or {})
            save_excluded_features(str(model_dir), excluded_features or [])

            models.append({
                "model_name": est,
                "model_path": str(model_dir),
                "metrics": {
                    "val_score": round(val_score, 6) if val_score is not None else None,
                    "test_score": round(test_score, 6) if test_score is not None else None,
                    "eval_metric": resolved_metric,
                    "greater_is_better": greater_is_better,
                },
                "speed_metrics": {},
                "leaderboard_rank": rank + 1,  # re-sorted below
            })

        if not models:
            raise ValueError("FLAML did not successfully fit any candidate model in the given time limit")

        models.sort(key=lambda m: (m["metrics"]["test_score"] if m["metrics"]["test_score"] is not None else m["metrics"]["val_score"]),
                    reverse=greater_is_better)
        for i, m in enumerate(models):
            m["leaderboard_rank"] = i + 1

        return {"models": models, "training_time_seconds": per_est_budget * len(models), "run_id": run_id}

    # --------------------------------------------------------- ts training
    def run_timeseries_training(
        self, dataset_id, df, target, timestamp_column, item_id_column,
        forecast_horizon, freq, time_limit=3600, metric="auto", presets="medium_quality",
    ) -> dict:
        from flaml import AutoML
        from flaml.automl.ml import sklearn_metric_loss_score
        try:
            from flaml.automl.ml import is_min_metric
        except ImportError:
            is_min_metric = lambda name: name in ("rmse", "mae", "mse", "mape", "log_loss")

        if item_id_column and df[item_id_column].nunique() > 1:
            raise ValueError(
                "FLAML time-series support here is single-series only — "
                "multi-series/panel forecasting needs FLAML's TFT estimator, "
                "which requires extra torch dependencies not installed in this image"
            )

        run_id = str(uuid.uuid4())[:8]
        run_dir = Path(settings.model_dir) / dataset_id / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        work = df[[timestamp_column, target]].copy()
        work[timestamp_column] = pd.to_datetime(work[timestamp_column])
        work = work.sort_values(timestamp_column).drop_duplicates(subset=[timestamp_column]).reset_index(drop=True)
        work = work.rename(columns={timestamp_column: "ds", target: "y"})

        if len(work) <= forecast_horizon * 2:
            raise ValueError(f"Not enough rows ({len(work)}) for a forecast horizon of {forecast_horizon}")

        train_work = work.iloc[:-forecast_horizon].reset_index(drop=True)
        test_work = work.iloc[-forecast_horizon:].reset_index(drop=True)

        resolved_metric = "mape" if metric == "auto" else metric
        greater_is_better = not is_min_metric(resolved_metric)
        per_est_budget = max(5, time_limit // len(_TS_CANDIDATES))
        # Split each candidate's budget: half to fit+evaluate against the true
        # held-out tail (genuine test_score), half to refit on the FULL series
        # afterward so the saved model can forecast genuinely beyond the last
        # known date (mirrors PyCaret's compare-then-finalize_model pattern).
        half_budget = max(5, per_est_budget // 2)
        start_time = time.time()
        total_candidates = len(_TS_CANDIDATES)

        models = []
        for rank, est in enumerate(_TS_CANDIDATES):
            write_progress(
                dataset_id, current_model=est, models_done=rank,
                elapsed_seconds=time.time() - start_time, time_limit=time_limit,
                percent=(rank / total_candidates) * 100,
            )
            try:
                eval_automl = AutoML()
                eval_automl.fit(
                    dataframe=train_work, label="y", time_col="ds",
                    task="ts_forecast", period=forecast_horizon,
                    time_budget=half_budget, metric=resolved_metric,
                    estimator_list=[est], eval_method="holdout", verbose=0,
                )
            except Exception:
                continue  # this estimator isn't viable for this data — skip it

            val_loss = eval_automl.best_loss
            val_score = (1.0 - val_loss) if greater_is_better else val_loss

            try:
                test_pred = eval_automl.predict(test_work[["ds"]])
                test_loss = sklearn_metric_loss_score(
                    resolved_metric, y_predict=np.asarray(test_pred), y_true=test_work["y"].values,
                )
                test_score = (1.0 - test_loss) if greater_is_better else test_loss
            except Exception:
                test_score = None

            try:
                final_automl = AutoML()
                final_automl.fit(
                    dataframe=work, label="y", time_col="ds",
                    task="ts_forecast", period=forecast_horizon,
                    time_budget=half_budget, metric=resolved_metric,
                    estimator_list=[est], eval_method="holdout", verbose=0,
                )
            except Exception:
                final_automl = eval_automl  # fall back to the eval fit if the full refit fails

            model_dir = run_dir / est
            _save(final_automl, model_dir)
            _save_ts_meta(model_dir, target)

            models.append({
                "model_name": est,
                "model_path": str(model_dir),
                "metrics": {
                    "val_score": round(val_score, 6) if val_score is not None else None,
                    "test_score": round(test_score, 6) if test_score is not None else None,
                    "eval_metric": resolved_metric,
                    "greater_is_better": greater_is_better,
                },
                "speed_metrics": {},
                "leaderboard_rank": rank + 1,
            })

        if not models:
            raise ValueError("FLAML did not successfully fit any candidate time-series model in the given time limit")

        models.sort(
            key=lambda m: (m["metrics"]["test_score"] if m["metrics"]["test_score"] is not None else m["metrics"]["val_score"]),
            reverse=greater_is_better,
        )
        for i, m in enumerate(models):
            m["leaderboard_rank"] = i + 1

        return {"models": models, "training_time_seconds": per_est_budget * len(models), "run_id": run_id}

    def forecast(self, model_path, file_path, timeseries_config, model_name=None) -> dict:
        cfg = timeseries_config
        meta = _load_ts_meta(model_path)
        target = meta["target"]
        automl = _load_automl(model_path)

        df = load_full_data(file_path)
        timestamp_column = cfg["timestamp_column"]
        horizon = cfg.get("forecast_horizon") or 14
        freq = cfg.get("freq")

        work = df[[timestamp_column, target]].copy()
        work[timestamp_column] = pd.to_datetime(work[timestamp_column])
        work = work.sort_values(timestamp_column).drop_duplicates(subset=[timestamp_column]).reset_index(drop=True)

        future_dates = _future_timestamps(work[timestamp_column], horizon, freq)
        future_df = pd.DataFrame({"ds": future_dates})
        preds = np.asarray(automl.predict(future_df))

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
                "timestamps": [pd.Timestamp(t).isoformat() for t in future_dates],
                "mean": [float(v) for v in preds],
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
    def predict(self, model_path, data, model_name=None, explain=False) -> list[dict]:
        automl = _load_automl(model_path)
        df = pd.DataFrame(data)
        X = _prep_frame(df, model_path)
        predictions = automl.predict(X)
        probabilities = None
        classes = getattr(automl, "classes_", None)
        if classes is not None:
            try:
                probabilities = automl.predict_proba(X)
            except Exception:
                probabilities = None
        return _rows_from_predictions(X, predictions, probabilities, classes if classes is not None else [])

    def predict_over_dataset(self, model_path, df, target_column=None, limit=1000, model_name=None) -> dict:
        automl = _load_automl(model_path)
        X = _prep_frame(df, model_path, target_column)
        if limit:
            X = X.head(limit)
        predictions = automl.predict(X)
        probabilities = None
        classes = getattr(automl, "classes_", None)
        if classes is not None:
            try:
                probabilities = automl.predict_proba(X)
            except Exception:
                probabilities = None
        return {"columns": list(X.columns), "rows": _rows_from_predictions(X, predictions, probabilities, classes if classes is not None else [])}

    def score_to_csv(self, model_path, df, out_path, target_column=None, chunk_size=20000,
                     progress_cb: Callable[[int, int], None] | None = None, model_name=None) -> int:
        automl = _load_automl(model_path)
        X = _prep_frame(df, model_path, target_column)
        classes = getattr(automl, "classes_", None)
        total = len(X)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        header = True
        for start in range(0, total, chunk_size):
            chunk = X.iloc[start:start + chunk_size]
            out = chunk.copy()
            out["prediction"] = automl.predict(chunk)
            if classes is not None:
                try:
                    proba = automl.predict_proba(chunk)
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
        automl = _load_automl(model_path)
        return "classification" if getattr(automl, "classes_", None) is not None else "regression"

    # ------------------------------------------------- explainability/analysis
    def feature_importance(self, model_path, file_path, target, model_name=None) -> dict:
        automl = _load_automl(model_path)
        estimator = getattr(automl.model, "estimator", None)
        names = list(getattr(automl, "feature_names_in_", []))
        if estimator is None or not hasattr(estimator, "feature_importances_") or not names:
            return {"features": []}
        importances = estimator.feature_importances_
        features = [{"feature": n, "importance": float(v)} for n, v in zip(names, importances)]
        features.sort(key=lambda f: abs(f["importance"]), reverse=True)
        return {"features": features[:50]}

    def visualizations(self, model_path, file_path, target, model_name=None) -> dict:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

        automl = _load_automl(model_path)
        df = load_full_data(file_path)
        if not target or target not in df.columns:
            raise ValueError("Target column not found")

        X = _prep_frame(df, model_path, target)
        y_true = df[target]
        y_pred = automl.predict(X)
        classes = getattr(automl, "classes_", None)
        proba = None
        if classes is not None:
            try:
                proba = automl.predict_proba(X)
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

        automl = _load_automl(model_path)

        df = load_full_data(file_path).head(200)
        X = _prep_frame(df, model_path, target)
        X_sample = X.head(min(50, len(X)))
        features_list = list(X_sample.columns)

        # Deliberately NOT shap.TreeExplainer(automl.model.estimator): FLAML's
        # wrapper applies its own internal encoding before handing data to the
        # raw estimator (confirmed empirically — sklearn's RandomForest/
        # ExtraTrees estimators reject the pandas 'category' dtype outright,
        # "could not convert string to float", since they never see raw
        # category dtype through FLAML's own predict path). Always going
        # through automl.predict()/predict_proba() (a black-box permutation
        # explainer) sidesteps needing to replicate each estimator's own
        # internal encoding correctly.
        classes = getattr(automl, "classes_", None)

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
            batch = _categorize(batch)
            if classes is not None:
                try:
                    proba = automl.predict_proba(batch)
                    return proba[:, -1].astype(float)
                except Exception:
                    pass
            return np.asarray(automl.predict(batch), dtype=float)

        n_evals = min(20 * len(features_list) + 1, 300)
        explainer = shap.PermutationExplainer(pred_fn, X_numeric.values.astype(float), max_evals=n_evals)
        shap_result = explainer(X_numeric.values.astype(float), max_evals=n_evals)

        preds = automl.predict(X_sample)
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
        serve_py = '''"""Minimal FastAPI server for a FLAML model exported from Sight2Insight."""
import pickle
from fastapi import FastAPI
from pydantic import BaseModel

with open("/app/model/automl.pkl", "rb") as f:
    automl = pickle.load(f)

app = FastAPI(title="{model_name} (exported)")


class PredictRequest(BaseModel):
    data: list[dict]


@app.post("/predict")
def predict(body: PredictRequest):
    import pandas as pd
    df = pd.DataFrame(body.data)
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("category")
    preds = automl.predict(df)
    result = {{"predictions": preds.tolist() if hasattr(preds, "tolist") else list(preds)}}
    classes = getattr(automl, "classes_", None)
    if classes is not None:
        try:
            proba = automl.predict_proba(df)
            result["probabilities"] = [dict(zip([str(c) for c in classes], row.tolist())) for row in proba]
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
        requirements = f"fastapi\nuvicorn[standard]\nflaml=={self.version}\nxgboost\nlightgbm\nscikit-learn\npandas\n"
        readme = f"""# {model_name} — standalone deployment bundle (FLAML)

Exported from Sight2Insight. Contains the pickled FLAML AutoML wrapper plus a
minimal FastAPI server exposing `/predict`.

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
