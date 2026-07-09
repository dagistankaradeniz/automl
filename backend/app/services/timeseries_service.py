import uuid
import time
from pathlib import Path

import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

from app.config import settings

# All of AutoGluon's built-in time-series metrics (MASE, WQL, MAPE, SMAPE,
# RMSE, RMSLE, RMSSE, WAPE, SQL, MSE, MAE) are error/loss metrics — there is
# no "higher is better" option in the built-in set, unlike tabular's
# accuracy/R². Confirmed directly against AutoGluon rather than assumed:
# every one of them reports greater_is_better_internal=False.
DEFAULT_METRIC = "WQL"


def prepare_timeseries_data(
    df: pd.DataFrame,
    timestamp_column: str,
    item_id_column: str | None = None,
) -> TimeSeriesDataFrame:
    """Build an AutoGluon TimeSeriesDataFrame from a plain dataframe.

    Single-series datasets (no item_id_column) get a synthesized constant id
    so the same multi-series API applies uniformly.
    """
    df = df.copy()
    if not item_id_column:
        df["__item_id__"] = "series_1"
        item_id_column = "__item_id__"
    df[timestamp_column] = pd.to_datetime(df[timestamp_column])
    df = df.sort_values([item_id_column, timestamp_column]).reset_index(drop=True)
    return TimeSeriesDataFrame.from_data_frame(df, id_column=item_id_column, timestamp_column=timestamp_column)


def run_timeseries_training(
    dataset_id: str,
    ts_df: TimeSeriesDataFrame,
    target: str,
    time_limit: int = 3600,
    metric: str = "auto",
    presets: str = "medium_quality",
    forecast_horizon: int = 7,
    freq: str | None = None,
) -> dict:
    run_id = str(uuid.uuid4())[:8]
    model_dir = Path(settings.model_dir) / dataset_id / run_id
    model_dir.mkdir(parents=True, exist_ok=True)

    eval_metric = None if metric == "auto" else metric
    start_time = time.time()

    predictor = TimeSeriesPredictor(
        target=target,
        prediction_length=forecast_horizon,
        freq=freq,
        eval_metric=eval_metric,
        path=str(model_dir),
        verbosity=0,
    )
    predictor.fit(ts_df, time_limit=time_limit, presets=presets)
    training_time = time.time() - start_time

    leaderboard = predictor.leaderboard(ts_df)
    resolved_metric = eval_metric or DEFAULT_METRIC
    greater_is_better = False  # see module docstring above
    sign = -1

    models = []
    for _, row in leaderboard.iterrows():
        val = row.get("score_val")
        test = row.get("score_test")
        model_metrics = {
            "val_score": (float(val) * sign) if pd.notna(val) else None,
            "test_score": (float(test) * sign) if pd.notna(test) else None,
            "eval_metric": resolved_metric,
            "greater_is_better": greater_is_better,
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

    return {
        "models": models,
        "training_time_seconds": training_time,
        "run_id": run_id,
    }
