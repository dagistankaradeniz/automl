import re

import pandas as pd
import numpy as np

# "Natural" seasonal lags to test per inferred pandas frequency (base alias,
# e.g. "5T" -> "T"). Each is (lag_in_periods, human label). Kept small and
# heuristic on purpose — this is exploratory signal for the EDA page, not a
# replacement for a real seasonal decomposition.
_FREQ_SEASONAL_LAGS: dict[str, list[tuple[int, str]]] = {
    "T": [(60, "hourly"), (1440, "daily")],
    "min": [(60, "hourly"), (1440, "daily")],
    "H": [(24, "daily"), (168, "weekly")],
    "D": [(7, "weekly"), (30, "monthly"), (365, "yearly")],
    "B": [(5, "weekly"), (21, "monthly"), (252, "yearly")],
    "W": [(4, "monthly"), (52, "yearly")],
    "M": [(12, "yearly")],
    "MS": [(12, "yearly")],
    "Q": [(4, "yearly")],
    "QS": [(4, "yearly")],
}
_FALLBACK_SEASONAL_LAGS: list[tuple[int, str]] = [
    (7, "weekly"), (12, "monthly/yearly"), (24, "daily (hourly data)"),
    (30, "monthly"), (52, "yearly (weekly data)"), (365, "yearly"),
]
# Cap how many numeric columns get trend/seasonality analysis — wide datasets
# (e.g. OWID's ~60-column COVID file) would otherwise multiply autocorr calls.
_MAX_TS_COLUMNS = 20


def _typical_delta_label(delta: "pd.Timedelta") -> str:
    secs = delta.total_seconds()
    if secs <= 0:
        return str(delta)
    units = [("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)]
    for name, size in units:
        if secs >= size:
            n = round(secs / size)
            return f"{n} {name}{'s' if n != 1 else ''}"
    return str(delta)


def _lags_for_delta(delta: "pd.Timedelta") -> list[tuple[int, str]]:
    """Same idea as _FREQ_SEASONAL_LAGS, keyed by the median observed gap
    instead of pandas' own (strict, all-or-nothing) infer_freq — used when
    infer_freq gives up because the series has even one irregular gap or
    duplicate, which real-world exports routinely do."""
    secs = delta.total_seconds()
    if secs <= 0:
        return _FALLBACK_SEASONAL_LAGS
    if secs < 3600:
        return [(60, "hourly"), (1440, "daily")]
    if secs < 5400:  # ~hourly
        return [(24, "daily"), (168, "weekly")]
    if 3600 * 20 <= secs <= 3600 * 28:  # ~daily
        return [(7, "weekly"), (30, "monthly"), (365, "yearly")]
    if 86400 * 5 <= secs <= 86400 * 9:  # ~weekly
        return [(4, "monthly"), (52, "yearly")]
    if 86400 * 25 <= secs <= 86400 * 35:  # ~monthly
        return [(12, "yearly")]
    return _FALLBACK_SEASONAL_LAGS


def _freq_base(freq: str) -> str:
    """"5T" -> "T", "W-SUN" -> "W" — strip the leading multiplier and any
    trailing anchor suffix pandas' infer_freq can attach."""
    m = re.match(r"\d*([A-Za-z]+)", freq)
    return (m.group(1) if m else freq).split("-")[0]


def _detect_timestamp_column(df: pd.DataFrame) -> str | None:
    """Best-effort single primary timestamp column: an existing datetime64
    column wins immediately; otherwise the object column with the highest
    successful pd.to_datetime parse rate, above a confidence floor. Numeric
    columns are never treated as timestamps (avoids misreading a plain
    integer column, e.g. "year" as 4 unique values, as epoch time)."""
    best_col, best_rate = None, 0.0
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            return str(col)
        # pandas 3.x infers a dedicated "str" dtype (not legacy "object") for
        # string columns by default — is_string_dtype catches both, a strict
        # `dtype != object` check would silently skip every string column.
        if not pd.api.types.is_string_dtype(s):
            continue
        non_null = s.notna().sum()
        if non_null < 10:
            continue
        parsed = pd.to_datetime(s, errors="coerce")
        rate = parsed.notna().sum() / non_null
        if rate >= 0.95 and s.nunique() > 5 and rate > best_rate:
            best_col, best_rate = str(col), rate
    return best_col


def _trend(y: np.ndarray) -> dict:
    mask = ~np.isnan(y)
    if mask.sum() < 5:
        return {"direction": "unknown", "strength": None}
    x = np.arange(len(y))[mask]
    yv = y[mask]
    slope = np.polyfit(x, yv, 1)[0]
    y_std = yv.std()
    if y_std == 0:
        return {"direction": "stable", "strength": 0.0}
    # Total modeled change over the series, in std-dev units — comparable
    # across columns regardless of their raw scale.
    strength = float(slope * len(y) / y_std)
    if abs(strength) < 0.5:
        direction = "stable"
    else:
        direction = "increasing" if strength > 0 else "decreasing"
    return {"direction": direction, "strength": round(strength, 3)}


def _seasonality(s: pd.Series, candidate_lags: list[tuple[int, str]]) -> dict:
    n = len(s)
    scored = []
    for lag, label in candidate_lags:
        if lag < 2 or lag > n // 3:
            continue
        try:
            ac = s.autocorr(lag=lag)
        except Exception:
            ac = None
        if ac is not None and pd.notna(ac):
            scored.append({"lag": lag, "label": label, "acf": round(float(ac), 3)})
    scored.sort(key=lambda r: abs(r["acf"]), reverse=True)
    best = scored[0] if scored else None
    detected = bool(best and abs(best["acf"]) >= 0.3)
    return {
        "detected": detected,
        "period": best["lag"] if detected else None,
        "period_label": best["label"] if detected else None,
        "strength": best["acf"] if detected else None,
        "candidate_lags": scored[:5],
    }


def run_timeseries_eda(df: pd.DataFrame, timestamp_col: str) -> dict:
    """Timestamp handling (parse rate, range, duplicate/missing periods) plus
    per-numeric-column trend direction and lag-based seasonality detection.
    Single-series only (no item_id/panel grouping) — matches the same
    constraint the FLAML/PyCaret/TPOT timeseries adapters already have."""
    ts = pd.to_datetime(df[timestamp_col], errors="coerce")
    valid = ts.notna()
    parse_success_rate = float(valid.sum() / len(ts)) if len(ts) else 0.0

    work = df.loc[valid].copy()
    work["_ts"] = ts[valid]
    work = work.sort_values("_ts")
    n_rows = len(work)

    result: dict = {
        "timestamp_column": str(timestamp_col),
        "parse_success_rate": round(parse_success_rate, 4),
        "n_rows": n_rows,
        "date_range": None,
        "duplicate_timestamps": 0,
        "inferred_freq": None,
        "typical_gap": None,
        "missing_periods": None,
        "columns": {},
    }
    if n_rows == 0:
        return result

    unique_ts = work["_ts"].drop_duplicates()
    result["date_range"] = {
        "start": work["_ts"].iloc[0].isoformat(),
        "end": work["_ts"].iloc[-1].isoformat(),
    }
    result["duplicate_timestamps"] = int(n_rows - len(unique_ts))

    if n_rows < 10:
        return result

    try:
        inferred = pd.infer_freq(unique_ts)
    except Exception:
        inferred = None
    result["inferred_freq"] = inferred

    # pd.infer_freq needs the ENTIRE series perfectly regular — a single
    # irregular gap (common in real exports) makes it give up and return
    # None, which would otherwise also silently drop gap detection and pick
    # a generic, less-relevant lag set. Fall back to the median observed gap.
    diffs = unique_ts.diff().dropna()
    typical_delta = diffs.median() if not diffs.empty else None
    if typical_delta is not None and pd.notna(typical_delta):
        result["typical_gap"] = _typical_delta_label(typical_delta)

    if inferred:
        try:
            expected = pd.date_range(unique_ts.iloc[0], unique_ts.iloc[-1], freq=inferred)
            result["missing_periods"] = max(0, len(expected) - len(unique_ts))
        except Exception:
            pass
    elif typical_delta is not None and pd.notna(typical_delta) and typical_delta.total_seconds() > 0:
        span = (unique_ts.iloc[-1] - unique_ts.iloc[0]).total_seconds()
        expected_count = int(span // typical_delta.total_seconds()) + 1
        result["missing_periods"] = max(0, expected_count - len(unique_ts))

    if inferred:
        candidate_lags = _FREQ_SEASONAL_LAGS.get(_freq_base(inferred), _FALLBACK_SEASONAL_LAGS)
    elif typical_delta is not None and pd.notna(typical_delta):
        candidate_lags = _lags_for_delta(typical_delta)
    else:
        candidate_lags = _FALLBACK_SEASONAL_LAGS

    numeric_cols = work.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols[:_MAX_TS_COLUMNS]:
        result["columns"][str(col)] = {
            "trend": _trend(work[col].to_numpy(dtype=float)),
            "seasonality": _seasonality(work[col], candidate_lags),
        }

    return result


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

    ts_col = _detect_timestamp_column(df)
    result["timeseries"] = run_timeseries_eda(df, ts_col) if ts_col else None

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
