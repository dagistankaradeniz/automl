"""Pluggable AutoML backend interface.

A project is bound to exactly one backend at creation (immutable). Every
model-touching operation for that project runs this adapter's methods inside
that library's dedicated Celery worker (the worker is the only place the
library is installed). The lean API/beat image imports this module only for
type/lazy-registry purposes and never instantiates a concrete adapter.

Method groups:
  * training      — called directly inside the training Celery task (real
                    DataFrames, in-worker).
  * batch scoring — score_to_csv, called directly inside the batch task.
  * dispatched    — everything else is invoked via automl_dispatch_task with
                    JSON-only args (model_path/file_path/model_name/…); the
                    worker loads any dataset off the shared data volume itself.

Concrete helpers (predict_source, cohort_analysis, compare) are implemented
once here in terms of the abstract primitives, so every adapter gets them for
free.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import pandas as pd


class AutoMLBackend(ABC):
    # Identity / capability flags (used by the API catalog + frontend gating).
    id: str = ""
    display_name: str = ""
    version: str = ""
    description: str = ""
    supports_timeseries: bool = False
    supports_onnx: bool = False
    supports_shap: bool = False

    # ----------------------------------------------------------------- training
    @abstractmethod
    def run_training(
        self,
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
        """Fit models and return
        {"models": [{model_name, metrics, speed_metrics, leaderboard_rank,
        [model_path]}], "training_time_seconds", "run_id"}. `problem_type` is
        the coarse "classification"/"regression" — the adapter resolves its
        own internal label vocabulary. Metrics must be sign-corrected to
        natural magnitude (loss metrics positive), with per-model
        greater_is_better recorded.

        `model_path` is optional per entry: the caller (train_models_task)
        defaults every ModelRecord to one shared run-level directory, matching
        AutoGluon's "one predictor directory, model= selects a member"
        convention. A backend whose models can't share a directory this way
        (e.g. H2O, where every model is its own independently saved artifact)
        sets its own model_path per entry to override that default."""

    def run_timeseries_training(
        self,
        dataset_id: str,
        df: pd.DataFrame,
        target: str,
        timestamp_column: str,
        item_id_column: str | None,
        forecast_horizon: int,
        freq: str | None,
        time_limit: int = 3600,
        metric: str = "auto",
        presets: str = "medium_quality",
    ) -> dict:
        raise NotImplementedError(f"{self.display_name} does not support time-series forecasting")

    # ---------------------------------------------------------------- inference
    @abstractmethod
    def predict(
        self, model_path: str, data: list[dict], model_name: str | None = None, explain: bool = False
    ) -> list[dict]:
        """Single-payload inference on inline records. Returns per-row
        {"input", "prediction", "probability", ["shap_values"]}."""

    @abstractmethod
    def predict_over_dataset(
        self,
        model_path: str,
        df: pd.DataFrame,
        target_column: str | None = None,
        limit: int = 1000,
        model_name: str | None = None,
    ) -> dict:
        """Score a whole DataFrame. Returns {"columns": [...], "rows": [...]}
        where each row is {"input", "prediction", "probability"}."""

    @abstractmethod
    def score_to_csv(
        self,
        model_path: str,
        df: pd.DataFrame,
        out_path: str,
        target_column: str | None = None,
        chunk_size: int = 20000,
        progress_cb: Callable[[int, int], None] | None = None,
        model_name: str | None = None,
    ) -> int:
        """Stream chunked scoring of a (possibly large) DataFrame to a CSV."""

    @abstractmethod
    def get_problem_type(self, model_path: str) -> str:
        """The model's resolved problem type (library-internal vocabulary)."""

    # --------------------------------------------------- explainability/analysis
    @abstractmethod
    def feature_importance(
        self, model_path: str, file_path: str, target: str, model_name: str | None = None
    ) -> dict:
        """{"features": [{feature, importance, ...}]}."""

    @abstractmethod
    def visualizations(
        self, model_path: str, file_path: str, target: str, model_name: str | None = None
    ) -> dict:
        """{"plots": {name: base64_png}}."""

    @abstractmethod
    def shap_values(
        self, model_path: str, file_path: str, target: str, model_name: str | None = None
    ) -> dict:
        """{"features", "mean_abs_shap", "samples"}."""

    # -------------------------------------------------------------------- export
    @abstractmethod
    def serving_export_files(self, model_name: str, model_path: str | None = None) -> dict:
        """Content strings for the standalone Dockerfile bundle. Keys are file
        names (serve.py, Dockerfile, requirements.txt, README.md); the router
        copies the model dir and zips — this only supplies the library-specific
        serving code.

        `model_path` is optional and unused by most adapters (their saved
        artifact is already self-sufficient). H2O uses it to lazily fetch a
        MOJO from the live cluster at export time — see its docstring."""

    def export_onnx(self, model_path: str, model_name: str, out_dir: str) -> dict:
        raise NotImplementedError(f"{self.display_name} does not support ONNX export")

    # ------------------------------------------------------------------ forecast
    def forecast(
        self, model_path: str, file_path: str, timeseries_config: dict, model_name: str | None = None
    ) -> dict:
        raise NotImplementedError(f"{self.display_name} does not support forecasting")

    # =========================================================================
    # Concrete helpers built on the primitives above — shared by all adapters.
    # =========================================================================
    def predict_source(
        self, model_path: str, file_path: str, target_column: str | None, limit: int, model_name: str | None = None
    ) -> dict:
        """Load a dataset off disk and score it (for the /predict source flow).
        The router stores the resulting Prediction rows (generic DB work)."""
        from app.services.file_service import load_full_data

        df = load_full_data(file_path)
        return self.predict_over_dataset(model_path, df, target_column, limit=limit, model_name=model_name)

    def cohort_analysis(
        self, model_path: str, file_path: str, target: str, model_name: str | None = None
    ) -> dict:
        from app.services.file_service import load_full_data
        from app.services.preprocessing_service import load_excluded_features
        from app.services.bias_service import run_cohort_analysis

        df = load_full_data(file_path)
        if target not in df.columns:
            raise ValueError("Target column not found in dataset")
        df = df[df[target].notna()].reset_index(drop=True).head(10000)
        if df.empty:
            raise ValueError("No rows with a valid target to analyze")

        result = self.predict_over_dataset(model_path, df, target_column=target, limit=10000, model_name=model_name)
        y_pred = [r["prediction"] for r in result["rows"]]
        problem_type = self.get_problem_type(model_path)
        excluded = load_excluded_features(model_path)
        return run_cohort_analysis(df, target, y_pred, problem_type, exclude=excluded)

    def compare(
        self,
        champion_path: str,
        champion_name: str,
        challenger_path: str,
        challenger_name: str,
        file_path: str,
        target: str,
        champion_id: str,
        challenger_id: str,
    ) -> dict:
        from app.services.file_service import load_full_data
        from app.services.bias_service import compute_prediction_metric

        df = load_full_data(file_path)
        if target not in df.columns:
            raise ValueError("Target column not found in dataset")
        df = df[df[target].notna()].reset_index(drop=True).head(10000)
        if df.empty:
            raise ValueError("No rows with a valid target to evaluate on")

        def score(path: str, name: str, model_id: str) -> dict:
            result = self.predict_over_dataset(path, df, target_column=target, limit=len(df), model_name=name)
            y_pred = [r["prediction"] for r in result["rows"]]
            problem_type = self.get_problem_type(path)
            metric = compute_prediction_metric(df[target], y_pred, problem_type)
            return {"model_id": model_id, "model_name": name, **metric}

        champion_result = score(champion_path, champion_name, champion_id)
        challenger_result = score(challenger_path, challenger_name, challenger_id)

        gib = champion_result["greater_is_better"]
        if champion_result["value"] == challenger_result["value"]:
            winner = "tie"
        elif (challenger_result["value"] > champion_result["value"]) == gib:
            winner = "challenger"
        else:
            winner = "champion"

        return {
            "champion": champion_result,
            "challenger": challenger_result,
            "winner": winner,
            "delta": round(challenger_result["value"] - champion_result["value"], 4),
        }
