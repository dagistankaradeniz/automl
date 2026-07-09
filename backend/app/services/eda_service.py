import pandas as pd
import numpy as np


def determine_problem_type(y: pd.Series) -> str:
    if y.dtype in (np.int64, np.float64):
        unique_ratio = y.nunique() / len(y)
        if unique_ratio < 0.05 and y.nunique() <= 50:
            return "classification"
        return "regression"
    return "classification"


def run_eda(df: pd.DataFrame, target: str | None = None) -> dict:
    result = {}

    missing_values = df.isnull().sum().to_dict()
    result["missing_values"] = {str(k): int(v) for k, v in missing_values.items() if v > 0}

    data_types = {str(k): str(v) for k, v in df.dtypes.items()}
    result["data_types"] = data_types

    unique_counts = {str(k): int(v) for k, v in df.nunique().to_dict().items()}
    result["unique_counts"] = unique_counts

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        num_stats = {}
        for col in numeric_cols:
            s = df[col]
            num_stats[str(col)] = {
                "min": float(s.min()) if pd.notna(s.min()) else None,
                "max": float(s.max()) if pd.notna(s.max()) else None,
                "mean": float(s.mean()) if pd.notna(s.mean()) else None,
                "median": float(s.median()) if pd.notna(s.median()) else None,
                "std": float(s.std()) if pd.notna(s.std()) else None,
                "missing": int(s.isnull().sum()),
                "skew": float(s.skew()) if pd.notna(s.skew()) else None,
            }
        result["numeric_stats"] = num_stats
    else:
        result["numeric_stats"] = None

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        cat_stats = {}
        for col in cat_cols:
            s = df[col]
            value_counts = s.value_counts().head(20).to_dict()
            cat_stats[str(col)] = {
                "unique_count": int(s.nunique()),
                "missing": int(s.isnull().sum()),
                "top_values": {str(k): int(v) for k, v in value_counts.items()},
            }
        result["categorical_stats"] = cat_stats
    else:
        result["categorical_stats"] = None

    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr().round(3)
        corr_dict = {}
        for col in corr.columns:
            corr_dict[str(col)] = {str(k): float(v) for k, v in corr[col].to_dict().items()}
        result["correlations"] = corr_dict
    else:
        result["correlations"] = None

    result["suggested_preprocessing"] = suggest_preprocessing(df, result)

    return result


def suggest_preprocessing(df: pd.DataFrame, eda: dict) -> dict:
    suggestions = {}
    for col in df.columns:
        col_suggestions = []
        col_str = str(col)
        missing_count = eda["missing_values"].get(col_str, 0)
        dtype = eda["data_types"].get(col_str, "")

        if missing_count > 0:
            total_rows = len(df)
            missing_pct = (missing_count / total_rows * 100) if total_rows else 0
            # Imputation options (AutoGluon imputes by default; these override it)...
            if "float" in dtype or "int" in dtype:
                col_suggestions.append("fill_missing_median")
                col_suggestions.append("fill_missing_mean")
                col_suggestions.append("fill_missing_zero")
            else:
                col_suggestions.append("fill_missing_mode")
                col_suggestions.append("fill_missing_constant")
            # ...and deletion options.
            col_suggestions.append("drop_missing_rows")
            if missing_pct >= 40:
                # Heavily-missing column: dropping it entirely is worth offering.
                col_suggestions.append("drop_column")

        if "object" in dtype or "category" in dtype:
            col_suggestions.append("one_hot_encode")
            col_suggestions.append("label_encode")
            unique_count = eda["unique_counts"].get(col_str, 0)
            if unique_count > 10:
                col_suggestions.append("target_encode")

        if "float" in dtype or "int" in dtype:
            col_suggestions.append("standard_scale")
            col_suggestions.append("minmax_scale")
            col_suggestions.append("robust_scale")
            if eda.get("numeric_stats", {}).get(col_str, {}).get("skew", 0) is not None:
                skew = eda["numeric_stats"][col_str]["skew"]
                if skew is not None and abs(skew) > 1:
                    col_suggestions.append("log_transform")
                    col_suggestions.append("box_cox")

        if not col_suggestions:
            col_suggestions.append("passthrough")

        suggestions[col_str] = col_suggestions

    return suggestions
