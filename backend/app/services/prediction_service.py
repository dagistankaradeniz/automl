import os
from typing import Callable

import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor

from app.config import settings
from app.services.preprocessing_service import load_imputers, transform_imputers, load_excluded_features


def _drop_excluded(df: pd.DataFrame, model_path: str) -> pd.DataFrame:
    """Drop columns excluded from training (see training_service) so the same
    fields the model never saw during training are never fed to it at
    inference either."""
    excluded = [c for c in load_excluded_features(model_path) if c in df.columns]
    return df.drop(columns=excluded) if excluded else df


def load_predictor(model_path: str) -> TabularPredictor:
    return TabularPredictor.load(model_path)


def predict(
    model_path: str,
    data: list[dict],
    X_background: pd.DataFrame | None = None,
    model_name: str | None = None,
) -> list[dict]:
    predictor = load_predictor(model_path)
    df = pd.DataFrame(data)
    df = _drop_excluded(df, model_path)

    # Apply the same train-fitted missing-value imputation used during training,
    # so inference inputs are handled consistently (no leakage, same fill values).
    imputers = load_imputers(model_path)
    if imputers:
        df = transform_imputers(df, imputers)

    # All models from one training run share a single AutoGluon predictor
    # directory (it's one multi-model ensemble); without `model=`, predict()
    # silently uses AutoGluon's own "best" pick regardless of which
    # ModelRecord the caller actually asked for.
    predictions = predictor.predict(df, model=model_name)
    probabilities = None
    # AutoGluon reports problem_type as "binary"/"multiclass" (not "classification").
    if predictor.problem_type in ("binary", "multiclass"):
        try:
            probabilities = predictor.predict_proba(df, model=model_name)
        except Exception:
            probabilities = None

    shap_values_list = None
    if X_background is not None and len(X_background) > 0:
        try:
            import shap
            X_sample = X_background.sample(min(50, len(X_background)))
            explainer = shap.Explainer(lambda d: predictor.predict(d, model=model_name), X_sample)
            shap_vals = explainer(df)
            shap_values_list = []
            for i in range(len(df)):
                vals = {}
                for j, col in enumerate(df.columns):
                    v = shap_vals.values[i, j] if hasattr(shap_vals, 'values') else shap_vals[i][j]
                    vals[col] = float(v) if not (isinstance(v, (np.floating,)) and np.isnan(v)) else 0.0
                shap_values_list.append(vals)
        except Exception:
            shap_values_list = None

    results = _rows_from_predictions(df, predictions, probabilities)
    if shap_values_list:
        for i, r in enumerate(results):
            r["shap_values"] = shap_values_list[i]
    return results


def _native(v):
    """Coerce numpy scalars / NaN to JSON-serializable Python values."""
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


def predict_over_dataset(
    model_path: str,
    df: pd.DataFrame,
    target_column: str | None = None,
    limit: int = 1000,
    model_name: str | None = None,
) -> tuple[list, list[dict]]:
    """Run a saved model over a whole dataframe (a full uploaded data source).

    Drops the target column and any features excluded at training time,
    applies the model's persisted imputers, caps the number of rows scored,
    and returns per-row input + prediction dicts. `model_name` selects a
    specific ensemble member (see `predict()` for why this matters).
    """
    predictor = load_predictor(model_path)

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

    return list(X.columns), _rows_from_predictions(X, predictions, probabilities)


def score_to_csv(
    model_path: str,
    df: pd.DataFrame,
    out_path: str,
    target_column: str | None = None,
    chunk_size: int = 20000,
    progress_cb: Callable[[int, int], None] | None = None,
    model_name: str | None = None,
) -> int:
    """Score a whole (possibly large) dataframe, streaming results to a CSV.

    Processes in chunks so memory stays bounded and progress can be reported via
    ``progress_cb(rows_done, total_rows)`` after each chunk. Appends the model's
    ``prediction`` column (plus ``proba_<class>`` columns for classification).
    Returns the total number of rows scored. `model_name` selects a specific
    ensemble member (see `predict()` for why this matters).
    """
    predictor = load_predictor(model_path)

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
        # Still produce a (header-only) file so the job has a downloadable result.
        X.assign(prediction=pd.Series(dtype=object)).head(0).to_csv(out_path, index=False)

    return total
