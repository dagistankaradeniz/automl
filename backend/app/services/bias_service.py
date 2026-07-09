import re

import pandas as pd


# Column-name tokens that commonly denote a legally/ethically protected or
# otherwise sensitive attribute. Matching is whole-token (after splitting on
# case/underscore/space boundaries) so e.g. "average_mileage" does not match
# "age". This is a heuristic, not a legal determination — it exists to surface
# columns worth a human look, not to make the call automatically.
SENSITIVE_KEYWORDS = {
    "gender", "sex", "race", "ethnicity", "ethnic", "religion", "religious",
    "nationality", "marital", "disability", "disabled", "handicap",
    "pregnant", "pregnancy", "veteran", "citizenship", "language",
    "income", "zipcode", "zip", "postal", "ssn", "orientation", "age",
    "ancestry", "immigrant", "immigration",
}
# Multi-word phrases checked against the space-joined token list, for names
# that only read as sensitive as a whole (e.g. "origin" alone is too broad).
SENSITIVE_PHRASES = {
    "national origin", "sexual orientation", "marital status",
    "postal code", "zip code", "social security",
}

# Below this share, the smallest group in a column is considered
# underrepresented enough to flag (e.g. a category with <5% of rows).
UNDERREPRESENTED_THRESHOLD = 0.05
# Four-fifths rule: a common (if approximate) fairness threshold — a group's
# positive-outcome rate below 80% of the highest group's rate is flagged.
DISPARATE_IMPACT_THRESHOLD = 0.8
# Regression: flag if the spread of per-group target means, relative to the
# overall mean, exceeds this fraction.
REGRESSION_DISPARITY_THRESHOLD = 0.2
MAX_GROUPS_ANALYZED = 20
MIN_GROUP_SIZE_FOR_RATE = 5
# Cohort analysis: flag a group whose error is this much worse than overall,
# relative to the overall metric value (e.g. 15% worse accuracy/MAE).
COHORT_GAP_THRESHOLD = 0.15


def _tokenize(col: str) -> list[str]:
    # Split camelCase boundaries, then any run of non-alphanumeric chars.
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(col))
    return [p.lower() for p in re.split(r"[^a-zA-Z0-9]+", s) if p]


def _match_sensitive_name(col: str) -> str | None:
    tokens = _tokenize(col)
    for t in tokens:
        if t in SENSITIVE_KEYWORDS:
            return t
    normalized = " ".join(tokens)
    for phrase in SENSITIVE_PHRASES:
        if phrase in normalized:
            return phrase
    return None


def _is_groupable(s: pd.Series) -> bool:
    """Whether a column is low-cardinality enough to analyze by group."""
    n = s.nunique(dropna=True)
    if n < 2 or n > MAX_GROUPS_ANALYZED:
        return False
    # An (almost) all-unique column is an identifier, not a category.
    if n >= 0.9 * len(s.dropna()):
        return False
    if pd.api.types.is_numeric_dtype(s) and n > 10:
        # Numeric columns can still be "groupable" (e.g. number of children),
        # but wide-range numerics with >10 distinct values are more likely
        # continuous — skip group analysis, name-based flagging still applies.
        return False
    return True


def _group_distribution(s: pd.Series) -> tuple[dict, float, float, int]:
    counts = s.value_counts(dropna=True)
    total = int(counts.sum())
    dist = {
        str(k): {"count": int(v), "share": round(float(v) / total, 4)}
        for k, v in counts.items()
    }
    shares = [d["share"] for d in dist.values()]
    return dist, min(shares), max(shares), len(dist)


def _classification_disparity(df: pd.DataFrame, col: str, target: str) -> dict | None:
    sub = df[[col, target]].dropna()
    if sub.empty:
        return None
    target_counts = sub[target].value_counts()
    if len(target_counts) != 2:
        return None  # only binary outcomes are meaningful for a rate ratio
    positive_class = target_counts.idxmin()  # heuristic: minority class = "positive"/at-risk outcome

    group_values = {}
    for grp, gdf in sub.groupby(col):
        n = len(gdf)
        if n < MIN_GROUP_SIZE_FOR_RATE:
            continue
        rate = float((gdf[target] == positive_class).mean())
        group_values[str(grp)] = {"value": round(rate, 4), "count": n}

    if len(group_values) < 2:
        return None

    rates = [g["value"] for g in group_values.values()]
    max_rate = max(rates)
    disparity_ratio = round(min(rates) / max_rate, 4) if max_rate > 0 else None
    flag = disparity_ratio is not None and disparity_ratio < DISPARATE_IMPACT_THRESHOLD

    return {
        "type": "classification",
        "metric": "positive_rate",
        "positive_class": str(positive_class),
        "note": "Positive class is a heuristic guess (the less frequent target value) — verify it matches the outcome you actually care about.",
        "group_values": group_values,
        "disparity_ratio": disparity_ratio,
        "flag": flag,
    }


def _regression_disparity(df: pd.DataFrame, col: str, target: str) -> dict | None:
    sub = df[[col, target]].dropna()
    if sub.empty:
        return None

    group_values = {}
    for grp, gdf in sub.groupby(col):
        n = len(gdf)
        if n < MIN_GROUP_SIZE_FOR_RATE:
            continue
        group_values[str(grp)] = {"value": round(float(gdf[target].mean()), 4), "count": n}

    if len(group_values) < 2:
        return None

    means = [g["value"] for g in group_values.values()]
    overall_mean = float(sub[target].mean())
    spread = max(means) - min(means)
    relative_spread = round(abs(spread / overall_mean), 4) if overall_mean not in (0, None) else None
    flag = relative_spread is not None and relative_spread > REGRESSION_DISPARITY_THRESHOLD

    return {
        "type": "regression",
        "metric": "mean",
        "group_values": group_values,
        "relative_spread": relative_spread,
        "flag": flag,
    }


def run_bias_detection(df: pd.DataFrame, target: str | None = None, problem_type: str | None = None) -> dict:
    """Heuristic per-column bias report, computed alongside EDA.

    For every column: flags names matching common protected attributes, flags
    severely underrepresented subgroups, and — if a target is already known —
    flags outcome disparity between groups (four-fifths rule for binary
    classification, relative mean-gap for regression). This is a screening
    heuristic meant to prompt human review, not a fairness certification.
    """
    is_binary_target = (
        target is not None and target in df.columns
        and df[target].nunique(dropna=True) == 2
    )
    is_regression_target = (
        target is not None and target in df.columns
        and problem_type == "regression"
    )

    columns_report = {}
    flagged = []
    high_risk = []

    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        sensitive_match = _match_sensitive_name(col)
        is_sensitive_name = sensitive_match is not None
        groupable = _is_groupable(s)

        entry = {
            "sensitive_name_match": sensitive_match,
            "is_sensitive_name": is_sensitive_name,
            "groupable": groupable,
            "group_count": None,
            "min_group_share": None,
            "max_group_share": None,
            "underrepresented": False,
            "group_distribution": None,
            "target_disparity": None,
            "risk_level": "none",
            "reasons": [],
        }

        if groupable:
            dist, min_share, max_share, n_groups = _group_distribution(s)
            entry["group_distribution"] = dist
            entry["group_count"] = n_groups
            entry["min_group_share"] = round(min_share, 4)
            entry["max_group_share"] = round(max_share, 4)
            entry["underrepresented"] = min_share < UNDERREPRESENTED_THRESHOLD

            if (is_sensitive_name or entry["underrepresented"]) and target:
                if is_binary_target:
                    entry["target_disparity"] = _classification_disparity(df, col, target)
                elif is_regression_target:
                    entry["target_disparity"] = _regression_disparity(df, col, target)

        # --- risk scoring + human-readable reasons ---
        reasons = []
        disparity = entry["target_disparity"]
        disparity_flag = bool(disparity and disparity.get("flag"))

        if is_sensitive_name:
            reasons.append(f"Column name matches a commonly protected attribute ('{sensitive_match}').")
        if entry["underrepresented"]:
            smallest = min(entry["group_distribution"].items(), key=lambda kv: kv[1]["share"])
            reasons.append(
                f"Smallest group ('{smallest[0]}') is only {smallest[1]['share']:.1%} of rows — "
                f"may be underrepresented for reliable model behavior."
            )
        if disparity_flag:
            if disparity["type"] == "classification":
                reasons.append(
                    f"Outcome rate varies sharply by group (disparity ratio "
                    f"{disparity['disparity_ratio']:.2f}, four-fifths rule threshold is 0.80)."
                )
            else:
                reasons.append(
                    f"Average target value varies {disparity['relative_spread']:.1%} across groups "
                    f"relative to the overall mean."
                )

        if is_sensitive_name and disparity_flag:
            risk = "high"
        elif is_sensitive_name and entry["underrepresented"]:
            risk = "high"
        elif is_sensitive_name:
            risk = "medium"
        elif entry["underrepresented"] and disparity_flag:
            risk = "medium"
        elif entry["underrepresented"]:
            risk = "low"
        else:
            risk = "none"

        entry["risk_level"] = risk
        entry["reasons"] = reasons
        columns_report[str(col)] = entry

        if risk != "none":
            flagged.append(str(col))
        if risk == "high":
            high_risk.append(str(col))

    return {
        "target_column": target,
        "columns": columns_report,
        "flagged_columns": flagged,
        "high_risk_columns": high_risk,
    }


def compute_prediction_metric(y_true: pd.Series, y_pred: list, problem_type: str) -> dict:
    """Overall accuracy (classification) or MAE (regression) for a set of
    predictions against ground truth. Shared by champion/challenger
    comparison (run_cohort_analysis computes its own per-row version since it
    also needs the row-level values for grouping)."""
    is_classification = problem_type != "regression"
    y_true = y_true.reset_index(drop=True)
    y_pred_s = pd.Series(list(y_pred)).reset_index(drop=True)
    if is_classification:
        value = float((y_true.astype(str) == y_pred_s.astype(str)).mean())
        return {"name": "accuracy", "value": round(value, 4), "greater_is_better": True, "n": int(len(y_true))}
    value = float((y_true.astype(float) - y_pred_s.astype(float)).abs().mean())
    return {"name": "mae", "value": round(value, 4), "greater_is_better": False, "n": int(len(y_true))}


def run_cohort_analysis(
    df: pd.DataFrame,
    target: str,
    y_pred: list,
    problem_type: str,
    exclude: list[str] | None = None,
) -> dict:
    """Post-training fairness/quality check: does this model perform worse
    for some subgroups than others?

    Unlike `run_bias_detection` (which screens raw data before training),
    this slices *actual model performance* — accuracy for classification,
    mean absolute error for regression — by each low-cardinality column, so
    it needs real predictions (`y_pred`, aligned by position with `df`).
    """
    exclude = set(exclude or [])
    # Accept either AutoGluon's internal labels ("binary"/"multiclass") or the
    # coarser "classification" — only "regression" should take the MAE path.
    is_classification = problem_type != "regression"

    y_true = df[target].reset_index(drop=True)
    y_pred_s = pd.Series(list(y_pred)).reset_index(drop=True)

    if is_classification:
        metric_name, greater_is_better = "accuracy", True
        per_row = (y_true == y_pred_s).astype(float)
    else:
        metric_name, greater_is_better = "mae", False
        per_row = (y_true.astype(float) - y_pred_s.astype(float)).abs()

    overall_value = float(per_row.mean())

    cohorts = {}
    flagged_columns = []

    for col in df.columns:
        if col == target or col in exclude:
            continue
        s = df[col].reset_index(drop=True)
        if not _is_groupable(s):
            continue

        tmp = pd.DataFrame({"grp": s, "metric_val": per_row})
        groups = {}
        for grp_val, gdf in tmp.groupby("grp"):
            n = len(gdf)
            if n < MIN_GROUP_SIZE_FOR_RATE:
                continue
            metric_value = float(gdf["metric_val"].mean())
            gap = (overall_value - metric_value) if greater_is_better else (metric_value - overall_value)
            groups[str(grp_val)] = {
                "metric": round(metric_value, 4),
                "count": n,
                "gap": round(gap, 4),
            }

        if len(groups) < 2:
            continue

        worst_group, worst_info = max(groups.items(), key=lambda kv: kv[1]["gap"])
        relative_gap = abs(worst_info["gap"]) / (abs(overall_value) or 1)
        flagged = worst_info["gap"] > 0 and relative_gap > COHORT_GAP_THRESHOLD

        cohorts[str(col)] = {
            "groups": groups,
            "worst_group": worst_group,
            "worst_gap": worst_info["gap"],
            "flagged": flagged,
        }
        if flagged:
            flagged_columns.append(str(col))

    return {
        "target_column": target,
        "overall_metric": {
            "name": metric_name,
            "value": round(overall_value, 4),
            "n": int(len(y_true)),
            "greater_is_better": greater_is_better,
        },
        "cohorts": cohorts,
        "flagged_columns": flagged_columns,
    }
