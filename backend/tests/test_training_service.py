import numpy as np
import pandas as pd

from app.services.data_prep import prepare_data
from app.services.automl.autogluon_backend import (
    _map_problem_type as map_problem_type,
    _resolve_metric as resolve_metric,
)
from app.services.preprocessing_service import (
    fit_imputers, apply_deletion, save_imputers, load_imputers, transform_imputers,
)


def test_map_problem_type_regression_passthrough():
    y = pd.Series([1.0, 2.5, 3.3, 9.9])
    assert map_problem_type("regression", y) == "regression"


def test_map_problem_type_binary():
    y = pd.Series([0, 1, 1, 0, 1])
    assert map_problem_type("classification", y) == "binary"


def test_map_problem_type_multiclass():
    y = pd.Series(["a", "b", "c", "a", "d"])
    assert map_problem_type("classification", y) == "multiclass"


def test_resolve_metric_explicit_wins():
    assert resolve_metric("f1", "binary") == "f1"


def test_resolve_metric_auto_classification():
    assert resolve_metric("auto", "binary") == "accuracy"
    assert resolve_metric("auto", "multiclass") == "accuracy"


def test_resolve_metric_auto_regression():
    assert resolve_metric("auto", "regression") == "root_mean_squared_error"


def test_fit_imputers_uses_train_not_full_data():
    # Train-split median (48.0) differs from full-column median (50.0); the
    # fitted fill value must come from the train split to avoid leakage.
    train = pd.DataFrame({"f": [float(i) for i in range(97)], "y": [0, 1] * 48 + [0]})
    imputers = fit_imputers(train, {"f": ["fill_missing_median"]}, target="y")
    assert imputers["f"] == train["f"].median()


def test_prepare_data_imputes_all_splits_without_leftover_nans():
    df = pd.DataFrame({
        "f": [np.nan if i % 10 == 0 else float(i) for i in range(100)],
        "y": [i % 2 for i in range(100)],
    })
    train_df, val_df, test_df, *_ = prepare_data(
        df.copy(), "y", "classification",
        preprocessing_config={"f": ["fill_missing_median"]},
    )
    remaining = train_df["f"].isnull().sum() + val_df["f"].isnull().sum() + test_df["f"].isnull().sum()
    assert remaining == 0


def test_apply_deletion_drops_column_and_rows_but_never_target():
    df = pd.DataFrame({
        "keep": [1.0, np.nan, 3.0],
        "gone": [np.nan, np.nan, 1.0],
        "y": [np.nan, 1, 0],
    })
    out = apply_deletion(
        df,
        {"gone": ["drop_column"], "keep": ["drop_missing_rows"], "y": ["drop_column"]},
        target="y",
    )
    assert "gone" not in out.columns          # column dropped
    assert "y" in out.columns                  # target never dropped
    assert out["keep"].isnull().sum() == 0     # rows with missing 'keep' removed


def test_imputers_persist_and_reapply_at_inference(tmp_path):
    # Fit on train, persist, then reload and apply to a fresh inference row —
    # the same fitted value must fill the missing cell.
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "y": [0, 1, 0, 1]})
    imputers = fit_imputers(train, {"a": ["fill_missing_median"]}, target="y")
    save_imputers(str(tmp_path), imputers)

    reloaded = load_imputers(str(tmp_path))
    assert reloaded == imputers  # survived JSON roundtrip with native types

    inference = pd.DataFrame({"a": [np.nan]})
    filled = transform_imputers(inference, reloaded)
    assert filled["a"].iloc[0] == train["a"].median()


def test_load_imputers_missing_file_returns_empty(tmp_path):
    assert load_imputers(str(tmp_path)) == {}
