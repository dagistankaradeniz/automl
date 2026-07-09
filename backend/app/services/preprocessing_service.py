import json
import os

import pandas as pd


# Fitted imputers are persisted here, inside the model's run directory, so the
# exact train-fitted fill values can be re-applied at inference time.
IMPUTERS_FILENAME = "imputers.json"

# Columns excluded from training (e.g. flagged by the bias report) are
# snapshotted here at train time, so predictions against this model always
# drop the same columns — even if the dataset's current exclusion list
# changes later.
EXCLUDED_FEATURES_FILENAME = "excluded_features.json"


# Missing-data methods this service knows how to apply. Anything else that ends
# up in a saved config (scaling, encoding, …) is intentionally left to
# AutoGluon's own feature pipeline, which handles it during fit.
MISSING_DROP_ROWS = "drop_missing_rows"
MISSING_DROP_COLUMN = "drop_column"
MISSING_FILL_MEAN = "fill_missing_mean"
MISSING_FILL_MEDIAN = "fill_missing_median"
MISSING_FILL_MODE = "fill_missing_mode"
MISSING_FILL_ZERO = "fill_missing_zero"
MISSING_FILL_CONSTANT = "fill_missing_constant"

MISSING_METHODS = {
    MISSING_DROP_ROWS, MISSING_DROP_COLUMN,
    MISSING_FILL_MEAN, MISSING_FILL_MEDIAN, MISSING_FILL_MODE,
    MISSING_FILL_ZERO, MISSING_FILL_CONSTANT,
}

# When several imputation methods are (mistakenly) selected for one column, pick
# deterministically by this priority instead of erroring or double-applying.
_IMPUTE_PRIORITY = [
    MISSING_FILL_MEDIAN,
    MISSING_FILL_MEAN,
    MISSING_FILL_MODE,
    MISSING_FILL_ZERO,
    MISSING_FILL_CONSTANT,
]

CONSTANT_FILL = "Missing"


def apply_deletion(df: pd.DataFrame, config: dict | None, target: str | None = None) -> pd.DataFrame:
    """Apply the user's row/column deletion choices.

    Deletion is leakage-free (it doesn't depend on any learned statistic), so it
    runs on the full frame before the train/val/test split. The target column is
    never dropped; dropping rows on a *missing target* is left to
    ``prepare_data``. Column deletion runs first so we don't drop rows for a
    column we're about to remove entirely.
    """
    if not config:
        return df

    df = df.copy()

    for col, methods in config.items():
        if col == target or col not in df.columns:
            continue
        if MISSING_DROP_COLUMN in methods:
            df = df.drop(columns=[col])

    for col, methods in config.items():
        if col == target or col not in df.columns:
            continue
        if MISSING_DROP_ROWS in methods:
            df = df[df[col].notna()]

    return df.reset_index(drop=True)


def fit_imputers(train_df: pd.DataFrame, config: dict | None, target: str | None = None) -> dict:
    """Compute per-column fill values from the TRAINING split only.

    Returns ``{column: fill_value}``. Fitting on train alone (never val/test)
    keeps evaluation honest — no test-set statistic leaks into the fill value.
    Use the result with :func:`transform_imputers` on each split.
    """
    imputers: dict = {}
    if not config:
        return imputers

    for col, methods in config.items():
        if col == target or col not in train_df.columns:
            continue
        method = next((m for m in _IMPUTE_PRIORITY if m in methods), None)
        if method is None:
            continue
        value = _compute_fill_value(train_df[col], method)
        if value is not None:
            imputers[col] = value

    return imputers


def transform_imputers(df: pd.DataFrame, imputers: dict) -> pd.DataFrame:
    """Fill missing values using values previously fit on the training split."""
    if not imputers:
        return df
    df = df.copy()
    for col, value in imputers.items():
        if col in df.columns:
            df[col] = df[col].fillna(value)
    return df


def _compute_fill_value(s: pd.Series, method: str):
    """Fill value for a column, or ``None`` if it can't be computed.

    Returning ``None`` (e.g. an all-NaN training column, so mean/median is NaN)
    leaves the column's NaNs in place for AutoGluon to impute rather than
    filling with a meaningless NaN.
    """
    is_numeric = pd.api.types.is_numeric_dtype(s)

    if method == MISSING_FILL_MEAN and is_numeric:
        value = s.mean()
    elif method == MISSING_FILL_MEDIAN and is_numeric:
        value = s.median()
    elif method == MISSING_FILL_ZERO and is_numeric:
        value = 0
    elif method == MISSING_FILL_CONSTANT:
        value = 0 if is_numeric else CONSTANT_FILL
    else:
        # MODE, or a method not applicable to this dtype (e.g. "mean" on a
        # string column) — fall back to mode so NaNs still get removed.
        mode = s.mode(dropna=True)
        value = mode.iloc[0] if not mode.empty else None

    if value is not None and pd.isna(value):
        return None
    # Coerce numpy scalars (np.float64, np.int64, …) to native Python types so
    # the fitted value is JSON-serializable for persistence.
    if hasattr(value, "item"):
        value = value.item()
    return value


def save_imputers(model_path: str, imputers: dict) -> None:
    """Persist fitted imputers next to the model so inference can reuse them."""
    if not imputers:
        return
    try:
        with open(os.path.join(model_path, IMPUTERS_FILENAME), "w") as f:
            json.dump(imputers, f)
    except OSError:
        pass


def load_imputers(model_path: str) -> dict:
    """Load imputers saved during training; empty dict if none/unreadable."""
    path = os.path.join(model_path, IMPUTERS_FILENAME)
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_excluded_features(model_path: str, excluded_features: list[str]) -> None:
    """Persist the columns excluded from training next to the model."""
    if not excluded_features:
        return
    try:
        with open(os.path.join(model_path, EXCLUDED_FEATURES_FILENAME), "w") as f:
            json.dump(excluded_features, f)
    except OSError:
        pass


def load_excluded_features(model_path: str) -> list[str]:
    """Load excluded features saved during training; [] if none/unreadable."""
    path = os.path.join(model_path, EXCLUDED_FEATURES_FILENAME)
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []
