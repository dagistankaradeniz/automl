import os
import json
import time
import uuid
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from autogluon.tabular import TabularPredictor
from autogluon.core.metrics import get_metric
from autogluon.core.callbacks import AbstractCallback

from app.config import settings
from app.database import SyncSession
from app.models.db_models import Dataset
from app.services.preprocessing_service import (
    apply_deletion, fit_imputers, transform_imputers, save_imputers,
    save_excluded_features,
)


class TrainingProgressCallback(AbstractCallback):
    """Writes live progress to Dataset.training_progress as AutoGluon fits
    each model, so the UI can show real status instead of a bare spinner.

    AutoGluon has no built-in "% complete" — the total model count isn't
    fixed upfront, it depends on the time budget. So `percent` is a time-
    elapsed-vs-time_limit estimate (capped below 100 while running), and
    `current_model` / `models_done` are exact, sourced from AutoGluon's own
    before/after-model-fit hooks rather than estimated.
    """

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
        # trainer.get_model_names() is the authoritative fit-so-far count —
        # more robust than accumulating len(model_names) ourselves (HPO can
        # report multiple names per call; a crashed fit reports zero).
        self.models_done = len(trainer.get_model_names())
        self._write(current_model=None)
        return False


def map_problem_type(problem_type: str, y: pd.Series) -> str:
    if problem_type == "regression":
        return "regression"
    unique_vals = y.nunique()
    if unique_vals <= 2:
        return "binary"
    return "multiclass"


def count_missing_target(df: pd.DataFrame, target: str) -> int:
    """Number of rows whose target is missing/non-finite (NaN, Inf, -Inf)."""
    target_na = df[target].isin([np.inf, -np.inf]) | df[target].isnull()
    return int(target_na.sum())


def prepare_data(
    df: pd.DataFrame,
    target: str,
    problem_type: str,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    drop_missing_target: bool = False,
    preprocessing_config: dict | None = None,
    excluded_features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, str, dict]:
    # Row/column deletion is leakage-free, so apply it up front on the full frame.
    df = apply_deletion(df, preprocessing_config, target)

    # Columns the user excluded (e.g. flagged by the bias report) never reach
    # AutoGluon at all — dropped before the split, same as any other column
    # deletion, so they can't leak in via correlated features either.
    if excluded_features:
        drop_cols = [c for c in excluded_features if c in df.columns and c != target]
        if drop_cols:
            df = df.drop(columns=drop_cols)

    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Rows with a missing/non-finite target can't be used for supervised
    # training — AutoGluon rejects them outright ("label column cannot contain
    # non-finite values"). Either drop them (when the caller opted in) or fail
    # with an actionable message so the UI can offer to drop them.
    target_na = df[target].isin([np.inf, -np.inf]) | df[target].isnull()
    n_missing = int(target_na.sum())
    if n_missing:
        if not drop_missing_target:
            raise ValueError(
                f"Target column '{target}' has {n_missing} row(s) with missing or "
                f"non-finite values. Drop those rows to proceed with training."
            )
        df = df[~target_na].reset_index(drop=True)

    if df.empty:
        raise ValueError(
            f"Target column '{target}' has no valid (non-missing) values to train on."
        )

    X = df.drop(columns=[target])
    y = df[target]

    ag_problem_type = map_problem_type(problem_type, y)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=random_state
    )

    train_df = X_train.copy()
    train_df[target] = y_train

    val_df = X_val.copy()
    val_df[target] = y_val

    test_df = X_test.copy()
    test_df[target] = y_test

    # Fit imputation values on the TRAIN split only, then apply to every split.
    # This prevents val/test statistics from leaking into the fill values. The
    # fitted values are returned so they can be persisted and reused at inference.
    imputers = fit_imputers(train_df, preprocessing_config, target)
    if imputers:
        train_df = transform_imputers(train_df, imputers)
        val_df = transform_imputers(val_df, imputers)
        test_df = transform_imputers(test_df, imputers)

    return train_df, val_df, test_df, y_train, y_val, y_test, ag_problem_type, imputers


CLASSIFICATION_METRICS = {"accuracy", "f1", "roc_auc", "log_loss", "auto"}
REGRESSION_METRICS = {"r2", "rmse", "mae", "mean_absolute_error", "root_mean_squared_error", "auto"}


def resolve_metric(metric: str, problem_type: str) -> str:
    if metric != "auto":
        return metric
    return "accuracy" if problem_type in ("binary", "multiclass") else "root_mean_squared_error"


def run_training(
    dataset_id: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target: str,
    problem_type: str,
    time_limit: int = 3600,
    metric: str = "auto",
    presets: str = "medium_quality",
    hyperparameters: dict | None = None,
    imputers: dict | None = None,
    excluded_features: list[str] | None = None,
) -> dict:
    run_id = str(uuid.uuid4())[:8]
    model_dir = Path(settings.model_dir) / dataset_id / run_id
    model_dir.mkdir(parents=True, exist_ok=True)

    # Persist the train-fitted imputers alongside the model so inference applies
    # the exact same fill values (no leakage, consistent with training).
    save_imputers(str(model_dir), imputers or {})
    # Snapshot which columns were excluded from this run, so predictions
    # against this model always drop the same ones (see prediction_service).
    save_excluded_features(str(model_dir), excluded_features or [])

    combined_df = pd.concat([train_df, val_df], ignore_index=True)

    start_time = time.time()

    eval_metric = resolve_metric(metric, problem_type)
    save_path = str(model_dir)

    predictor = TabularPredictor(
        label=target,
        problem_type=problem_type,
        path=save_path,
        eval_metric=eval_metric,
    )

    fit_kwargs = dict(
        train_data=combined_df,
        time_limit=time_limit,
        presets=presets,
        verbosity=0,
        # Cap parallelism so AutoGluon doesn't fan out one fit per host CPU at
        # once — under this container's limited/shared memory, that fan-out is
        # what was driving the process over budget and getting SIGKILLed.
        num_cpus=1,
        callbacks=[TrainingProgressCallback(dataset_id, time_limit)],
    )
    if hyperparameters:
        fit_kwargs["hyperparameters"] = hyperparameters

    predictor.fit(**fit_kwargs)

    training_time = time.time() - start_time

    leaderboard = predictor.leaderboard(test_df, silent=True)

    # AutoGluon reports every metric as "higher is better" internally, so
    # loss-style metrics (RMSE, MAE, log_loss, ...) come back negated in the
    # leaderboard. Flip them back to their natural sign for display — a
    # regression leaderboard showing "-40979.6" for RMSE reads as broken.
    greater_is_better = bool(get_metric(eval_metric).greater_is_better_internal)
    sign = 1 if greater_is_better else -1

    models = []
    for _, row in leaderboard.iterrows():
        model_name = row["model"]
        model_metrics = {}
        speed_metrics = {}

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
            "model_name": model_name,
            "metrics": model_metrics,
            "speed_metrics": speed_metrics,
            "leaderboard_rank": int(row.name) + 1,
        })

    return {
        "models": models,
        "training_time_seconds": training_time,
        "leaderboard": leaderboard.to_dict(orient="records"),
        "run_id": run_id,
    }
