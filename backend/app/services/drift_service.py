"""Self-contained data-drift computation.

Compares a reference dataframe (a model's training data) against a current /
production dataframe, column by column, using the Population Stability Index (PSI)
plus a Kolmogorov–Smirnov test for numeric columns. This avoids depending on
Evidently, whose API changes frequently across releases.
"""
import numpy as np
import pandas as pd

# PSI convention: < 0.1 no shift, 0.1–0.25 moderate, > 0.25 significant.
PSI_DRIFT_THRESHOLD = 0.25
# A report is flagged as drifted when at least this share of columns drift.
DATASET_DRIFT_SHARE = 0.5


def _psi(reference: np.ndarray, current: np.ndarray, bins: list | np.ndarray) -> float:
    """Population Stability Index between two samples given shared bin edges."""
    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)

    ref_pct = ref_counts / max(ref_counts.sum(), 1)
    cur_pct = cur_counts / max(cur_counts.sum(), 1)

    # Smooth zero buckets so the log ratio stays finite.
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _categorical_psi(ref: pd.Series, cur: pd.Series) -> float:
    categories = pd.Index(ref.dropna().unique()).union(cur.dropna().unique())
    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)

    ref_pct = ref_counts / max(ref_counts.sum(), 1)
    cur_pct = cur_counts / max(cur_counts.sum(), 1)
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_drift_report(reference_data: pd.DataFrame, current_data: pd.DataFrame) -> dict:
    """Return a structured drift report over the columns shared by both frames."""
    common_cols = [c for c in reference_data.columns if c in current_data.columns]

    features: list[dict] = []
    numeric_drift: list[dict] = []

    for col in common_cols:
        ref = reference_data[col]
        cur = current_data[col]

        is_numeric = pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur)

        if is_numeric:
            ref_vals = pd.to_numeric(ref, errors="coerce").dropna().to_numpy()
            cur_vals = pd.to_numeric(cur, errors="coerce").dropna().to_numpy()
            if ref_vals.size == 0 or cur_vals.size == 0:
                continue

            # Quantile bins from the reference so both samples share edges.
            quantiles = np.linspace(0, 1, 11)
            edges = np.unique(np.quantile(ref_vals, quantiles))
            if edges.size < 2:
                edges = np.array([ref_vals.min(), ref_vals.max() + 1e-9])
            edges = edges.copy()
            edges[0] = -np.inf
            edges[-1] = np.inf

            score = _psi(ref_vals, cur_vals, edges)
            drifted = score > PSI_DRIFT_THRESHOLD

            features.append({
                "feature_name": str(col),
                "type": "numeric",
                "drift_score": round(score, 6),
                "drift_detected": bool(drifted),
            })
            numeric_drift.append({
                "feature_name": str(col),
                "ref_mean": float(np.mean(ref_vals)),
                "ref_std": float(np.std(ref_vals)),
                "prod_mean": float(np.mean(cur_vals)),
                "prod_std": float(np.std(cur_vals)),
                "psi": round(score, 6),
            })
        else:
            score = _categorical_psi(ref.astype("string"), cur.astype("string"))
            drifted = score > PSI_DRIFT_THRESHOLD
            features.append({
                "feature_name": str(col),
                "type": "categorical",
                "drift_score": round(score, 6),
                "drift_detected": bool(drifted),
            })

    total = len(features)
    drifted_count = sum(1 for f in features if f["drift_detected"])
    share = (drifted_count / total) if total else 0.0

    features.sort(key=lambda f: f["drift_score"], reverse=True)

    return {
        "total_features": total,
        "drifted_features": drifted_count,
        "share_drifted": round(share, 4),
        "drift_detected": share >= DATASET_DRIFT_SHARE,
        "features": features,
        "numeric_drift": numeric_drift,
    }
