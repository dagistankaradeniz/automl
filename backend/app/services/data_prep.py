"""Library-agnostic data preparation: train/val/test split + leakage-free
missing-value handling. Shared by every AutoML backend adapter — contains no
ML-library imports, so it can also live in the lean API/beat image.

Problem-type resolution (e.g. AutoGluon's binary/multiclass distinction) is
intentionally NOT done here — it's each adapter's job, since the internal
label vocabulary differs per library. This module only knows the coarse
"classification"/"regression" the user picked.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from app.services.preprocessing_service import (
    apply_deletion, fit_imputers, transform_imputers,
)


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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Split into train/val/test and fit imputers on train only.

    Returns (train_df, val_df, test_df, imputers). The imputers dict is fit on
    the train split alone (no val/test leakage) and returned so it can be
    persisted and reused at inference.
    """
    # Row/column deletion is leakage-free, so apply it up front on the full frame.
    df = apply_deletion(df, preprocessing_config, target)

    # Columns the user excluded (e.g. flagged by the bias report) never reach
    # the model at all — dropped before the split, same as any other column
    # deletion, so they can't leak in via correlated features either.
    if excluded_features:
        drop_cols = [c for c in excluded_features if c in df.columns and c != target]
        if drop_cols:
            df = df.drop(columns=drop_cols)

    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Rows with a missing/non-finite target can't be used for supervised
    # training. Either drop them (when the caller opted in) or fail with an
    # actionable message so the UI can offer to drop them.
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
    imputers = fit_imputers(train_df, preprocessing_config, target)
    if imputers:
        train_df = transform_imputers(train_df, imputers)
        val_df = transform_imputers(val_df, imputers)
        test_df = transform_imputers(test_df, imputers)

    return train_df, val_df, test_df, imputers
