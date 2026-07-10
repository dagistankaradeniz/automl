"""H2O AutoML adapter.

Unlike AutoGluon, H2O's AutoML run produces N independent H2O model objects —
there's no single "predictor directory + model= selects a member" concept.
Each model must be individually persisted (h2o.save_model), so every
ModelRecord gets its OWN model_path (a subdirectory under the training run's
directory, named after H2O's model_id), not a directory shared across the run.
`model_name` is H2O's model_id and doubles as the on-disk directory name.

Connects to a standalone H2O JVM server (client/server mode, see
Dockerfile.h2o-server) rather than embedding h2o.init() per-task — avoids
5-15s JVM boot latency on every request and keeps JVM heap sizing independent
of Celery's worker process lifecycle.

Imported only inside the H2O worker (via the lazy registry).
"""
from __future__ import annotations

import os
import io
import time
import base64
import uuid
from pathlib import Path
from typing import Callable

import pandas as pd
import numpy as np

from app.config import settings
from app.services.file_service import load_full_data
from app.services.preprocessing_service import (
    load_imputers, transform_imputers, load_excluded_features,
    save_imputers, save_excluded_features,
)
from app.services.automl.base import AutoMLBackend
from app.services.automl.progress import ProgressPoller

H2O_HOST = os.environ.get("H2O_HOST", "h2o")
H2O_PORT = int(os.environ.get("H2O_PORT", "54321"))

# H2O leaderboard metric columns that are "higher is better" — everything
# else in H2O's metric vocabulary (logloss, rmse, mse, mae, rmsle,
# mean_per_class_error, mean_residual_deviance, ...) is a loss/error metric.
_GREATER_IS_BETTER = {"auc", "aucpr", "r2"}


def _connect():
    import h2o
    h2o.init(ip=H2O_HOST, port=H2O_PORT, strict_version_check=False)
    return h2o


def _drop_excluded(df: pd.DataFrame, model_path: str) -> pd.DataFrame:
    excluded = [c for c in load_excluded_features(model_path) if c in df.columns]
    return df.drop(columns=excluded) if excluded else df


def _prep_frame(df: pd.DataFrame, model_path: str, target_column: str | None = None) -> pd.DataFrame:
    """Drop excluded features + apply persisted imputers (mirrors the
    AutoGluon adapter's prep steps — both read the same generic JSON files)."""
    X = df.drop(columns=[target_column]) if target_column and target_column in df.columns else df
    X = _drop_excluded(X, model_path)
    imputers = load_imputers(model_path)
    if imputers:
        X = transform_imputers(X, imputers)
    return X


def _rows_from_h2o_predictions(X: pd.DataFrame, pred_df: pd.DataFrame) -> list[dict]:
    """pred_df is h2o's predict() output (as_data_frame()'d): a 'predict'
    column plus, for classification, one probability column per class."""
    prob_cols = [c for c in pred_df.columns if c != "predict"]
    results = []
    for i in range(len(X)):
        row = {str(k): (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
               for k, v in X.iloc[i].to_dict().items()}
        pred_val = pred_df["predict"].iloc[i]
        pred_val = pred_val.item() if hasattr(pred_val, "item") else pred_val
        prob_dict = None
        if prob_cols:
            prob_dict = {c: float(pred_df[c].iloc[i]) for c in prob_cols}
        results.append({"input": row, "prediction": pred_val, "probability": prob_dict})
    return results


class H2OBackend(AutoMLBackend):
    id = "h2o"
    display_name = "H2O AutoML"
    version = "3.46.0.11"
    supports_timeseries = False
    supports_onnx = False
    supports_shap = True

    # -------------------------------------------------------------- training
    def run_training(
        self, dataset_id, train_df, val_df, test_df, target, problem_type,
        time_limit=3600, metric="auto", presets="medium_quality",
        hyperparameters=None, imputers=None, excluded_features=None,
    ) -> dict:
        from h2o.automl import H2OAutoML

        h2o = _connect()
        run_id = str(uuid.uuid4())[:8]
        run_dir = Path(settings.model_dir) / dataset_id / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        features = [c for c in train_df.columns if c != target]

        train_hf = h2o.H2OFrame(train_df)
        valid_hf = h2o.H2OFrame(val_df)
        test_hf = h2o.H2OFrame(test_df)
        if problem_type != "regression":
            train_hf[target] = train_hf[target].asfactor()
            valid_hf[target] = valid_hf[target].asfactor()
            test_hf[target] = test_hf[target].asfactor()

        aml_kwargs = dict(max_runtime_secs=time_limit, seed=1)
        # "presets"/"hyperparameters" are AutoGluon vocabulary with no H2O
        # equivalent — H2O's tuning knobs (max_models, sort_metric) are
        # different enough that we don't try to force a mapping here.
        if metric and metric != "auto":
            aml_kwargs["sort_metric"] = metric

        aml = H2OAutoML(**aml_kwargs)

        # H2O's own job API gives real progress (unlike PyCaret/TPOT's opaque
        # single blocking call) — poll it during the blocking aml.train() so
        # the UI shows genuine %/current-step instead of an elapsed-time
        # guess. `poll_start_ms` scopes each sample to jobs from THIS run: the
        # H2O server is a long-lived shared JVM (see module docstring), so its
        # job history otherwise accumulates every past training run too.
        poll_start_ms = int(time.time() * 1000) - 1000

        def _sample():
            jobs = h2o.api("GET /3/Jobs")["jobs"]
            recent = [j for j in jobs if (j.get("start_time") or 0) >= poll_start_ms]
            done = sum(1 for j in recent if j.get("status") == "DONE" and j.get("description") != "Parse")
            running = [j for j in recent if j.get("status") == "RUNNING"]
            if not running:
                return (None, done, None)
            top = next((j for j in running if j.get("description") == "AutoML build"), running[0])
            current_step = running[-1].get("description")  # most specific in-flight sub-job
            return (current_step, done, (top.get("progress") or 0) * 100)

        with ProgressPoller(dataset_id, time_limit, _sample):
            aml.train(x=features, y=target, training_frame=train_hf, validation_frame=valid_hf, leaderboard_frame=test_hf)

        lb = aml.leaderboard.as_data_frame()
        if lb.empty:
            raise ValueError("H2O AutoML did not train any models in the given time limit")
        metric_col = lb.columns[1]  # the column H2O itself ranked by
        greater_is_better = metric_col in _GREATER_IS_BETTER
        sign = 1 if greater_is_better else -1

        models = []
        for rank, row in enumerate(lb.itertuples(index=False)):
            model_id = row.model_id
            model = h2o.get_model(model_id)
            model_dir = run_dir / model_id
            model_dir.mkdir(parents=True, exist_ok=True)

            h2o.save_model(model=model, path=str(model_dir), force=True)
            # Every model gets its own directory (see module docstring) — the
            # generic imputer/excluded-feature JSON files are duplicated into
            # each rather than shared at the run level, keeping predict()'s
            # single model_path argument sufficient on its own.
            #
            # No MOJO download here: H2O AutoML leaderboards routinely run
            # 50-60+ models deep, and a MOJO+genmodel.jar REST round-trip per
            # model would multiply this loop's I/O cost for models nobody
            # will ever export (confirmed empirically — adding it here turned
            # a 90s training budget into ~6 minutes). serving_export_files
            # fetches the MOJO lazily, only for the one model actually
            # being exported.
            save_imputers(str(model_dir), imputers or {})
            save_excluded_features(str(model_dir), excluded_features or [])

            val = getattr(row, metric_col)
            score = (float(val) * sign) if pd.notna(val) else None
            fit_time = None
            try:
                fit_time = float(model._model_json["output"]["run_time"]) / 1000.0
            except Exception:
                pass

            models.append({
                "model_name": model_id,
                # H2O has no shared "one directory, N models" concept (unlike
                # AutoGluon) — every model is its own saved artifact, so this
                # ModelRecord needs its own model_path rather than the run-wide
                # default tasks.py otherwise falls back to.
                "model_path": str(model_dir),
                "metrics": {
                    # H2O's leaderboard reports one metric set (computed on the
                    # leaderboard_frame); val/test aren't split the way
                    # AutoGluon separates them, so both mirror the same value.
                    "val_score": score,
                    "test_score": score,
                    "eval_metric": metric_col,
                    "greater_is_better": greater_is_better,
                },
                "speed_metrics": {"fit_time": fit_time} if fit_time is not None else {},
                "leaderboard_rank": rank + 1,
            })

        return {"models": models, "training_time_seconds": None, "run_id": run_id}

    # ------------------------------------------------------------- inference
    def _load(self, model_path: str, model_name: str | None):
        h2o = _connect()
        name = model_name or Path(model_path).name
        try:
            return h2o, h2o.load_model(os.path.join(model_path, name))
        except Exception as e:
            # H2O's own exception classes (H2OResponseError, etc.) aren't
            # reliably picklable across the Celery worker->API boundary —
            # normalize to a plain ValueError with the real message so it
            # survives the round trip and still surfaces as a clean 400/500.
            raise ValueError(f"Failed to load H2O model '{name}': {e}") from None

    def predict(self, model_path, data, model_name=None, explain=False) -> list[dict]:
        h2o, model = self._load(model_path, model_name)
        df = pd.DataFrame(data)
        X = _prep_frame(df, model_path)
        pred = model.predict(h2o.H2OFrame(X)).as_data_frame()
        return _rows_from_h2o_predictions(X, pred)

    def predict_over_dataset(self, model_path, df, target_column=None, limit=1000, model_name=None) -> dict:
        h2o, model = self._load(model_path, model_name)
        X = _prep_frame(df, model_path, target_column)
        if limit:
            X = X.head(limit)
        pred = model.predict(h2o.H2OFrame(X)).as_data_frame()
        return {"columns": list(X.columns), "rows": _rows_from_h2o_predictions(X, pred)}

    def score_to_csv(self, model_path, df, out_path, target_column=None, chunk_size=20000,
                     progress_cb: Callable[[int, int], None] | None = None, model_name=None) -> int:
        h2o, model = self._load(model_path, model_name)
        X = _prep_frame(df, model_path, target_column)
        total = len(X)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        header = True
        for start in range(0, total, chunk_size):
            chunk = X.iloc[start:start + chunk_size]
            pred = model.predict(h2o.H2OFrame(chunk)).as_data_frame()
            out = chunk.copy()
            out["prediction"] = pred["predict"].values
            for c in pred.columns:
                if c != "predict":
                    out[f"proba_{c}"] = pred[c].values
            out.to_csv(out_path, mode="w" if header else "a", header=header, index=False)
            header = False
            if progress_cb:
                progress_cb(min(start + chunk_size, total), total)
        if total == 0:
            X.assign(prediction=pd.Series(dtype=object)).head(0).to_csv(out_path, index=False)
        return total

    def get_problem_type(self, model_path) -> str:
        # H2O's model_category: "Regression" | "Binomial" | "Multinomial".
        # The shared bias_service only branches on `!= "regression"`, so the
        # binomial/multinomial distinction doesn't need normalizing further.
        h2o, model = self._load(model_path, None)
        return model._model_json["output"]["model_category"].lower()

    # ------------------------------------------------- explainability/analysis
    def feature_importance(self, model_path, file_path, target, model_name=None) -> dict:
        h2o, model = self._load(model_path, model_name)
        try:
            varimp = model.varimp(use_pandas=True)
        except Exception:
            varimp = None
        if varimp is None or varimp.empty:
            return {"features": []}
        features = [
            {"feature": row["variable"], "importance": float(row.get("scaled_importance", row.get("relative_importance", 0)))}
            for _, row in varimp.iterrows()
        ]
        features.sort(key=lambda f: abs(f["importance"]), reverse=True)
        return {"features": features[:50]}

    def visualizations(self, model_path, file_path, target, model_name=None) -> dict:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

        h2o, model = self._load(model_path, model_name)
        df = load_full_data(file_path)
        if not target or target not in df.columns:
            raise ValueError("Target column not found")

        X = _prep_frame(df, model_path, target)
        y_true = df[target]
        pred = model.predict(h2o.H2OFrame(X)).as_data_frame()
        y_pred = pred["predict"]
        prob_cols = [c for c in pred.columns if c != "predict"]

        plots = {}
        unique_labels = sorted(y_true.unique())
        if len(unique_labels) <= 10 and prob_cols:
            fig, ax = plt.subplots(figsize=(6, 5))
            cm = confusion_matrix(y_true.astype(str), y_pred.astype(str), labels=[str(l) for l in unique_labels])
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(l) for l in unique_labels])
            disp.plot(ax=ax, cmap="Blues")
            ax.set_title("Confusion Matrix")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            plots["confusion_matrix"] = base64.b64encode(buf.getvalue()).decode()
            plt.close(fig)

            if len(unique_labels) == 2 and len(prob_cols) >= 2:
                fig, ax = plt.subplots(figsize=(6, 5))
                pos_col = [c for c in prob_cols if c != str(unique_labels[0])]
                pos_col = pos_col[0] if pos_col else prob_cols[-1]
                fpr, tpr, _ = roc_curve(y_true.astype(str) == str(unique_labels[1]), pred[pos_col])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
                ax.plot([0, 1], [0, 1], "k--")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curve")
                ax.legend()
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                plots["roc_curve"] = base64.b64encode(buf.getvalue()).decode()
                plt.close(fig)

        if target and pd.api.types.is_numeric_dtype(df[target]) and not prob_cols:
            fig, ax = plt.subplots(figsize=(6, 4))
            residuals = y_true.astype(float) - y_pred.astype(float)
            ax.scatter(y_pred.astype(float), residuals, alpha=0.3)
            ax.axhline(y=0, color="r", linestyle="--")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Residuals")
            ax.set_title("Residual Plot")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            plots["residual_plot"] = base64.b64encode(buf.getvalue()).decode()
            plt.close(fig)

        return {"plots": plots}

    def shap_values(self, model_path, file_path, target, model_name=None) -> dict:
        import numpy as np

        h2o, model = self._load(model_path, model_name)
        df = load_full_data(file_path).head(200)
        X = _prep_frame(df, model_path, target)
        X_sample = X.head(min(50, len(X)))
        features_list = list(X_sample.columns)

        # H2O supports exact Shapley contributions natively for tree-based
        # algos (GBM/DRF/XGBoost); everything else (GLM, StackedEnsemble,
        # DeepLearning) raises — fall back to a generic permutation explainer.
        contrib_df = None
        try:
            contrib_hf = model.predict_contributions(h2o.H2OFrame(X_sample))
            contrib_df = contrib_hf.as_data_frame()
        except Exception:
            contrib_df = None

        if contrib_df is not None:
            bias_col = "BiasTerm" if "BiasTerm" in contrib_df.columns else None
            contrib_cols = [c for c in contrib_df.columns if c != bias_col]
            mean_shap = {c: float(np.mean(np.abs(contrib_df[c]))) for c in contrib_cols}
            samples = []
            preds = model.predict(h2o.H2OFrame(X_sample)).as_data_frame()["predict"]
            for i in range(len(X_sample)):
                samples.append({
                    "features": {k: (v.item() if hasattr(v, "item") else v) for k, v in X_sample.iloc[i].to_dict().items()},
                    "shap_values": {c: float(contrib_df[c].iloc[i]) for c in contrib_cols},
                    "base_value": float(contrib_df[bias_col].iloc[i]) if bias_col else 0.0,
                    "prediction": float(preds.iloc[i]) if pd.api.types.is_numeric_dtype(preds) else 0.0,
                })
            return {
                "features": contrib_cols,
                "mean_abs_shap": [{"feature": k, "value": v} for k, v in sorted(mean_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:30]],
                "samples": samples,
            }

        import shap

        # shap.PermutationExplainer needs a purely numeric matrix to perturb
        # (it does arithmetic like subtraction between rows internally) — raw
        # categorical strings blow up with "unsupported operand type(s) for -:
        # 'str' and 'str'". Factorize categoricals to integer codes for SHAP's
        # math, and decode back to the original strings inside pred_fn before
        # they ever reach H2O (which expects the real category levels it was
        # trained on, not arbitrary integers).
        cat_maps: dict[str, np.ndarray] = {}
        X_numeric = X_sample.copy()
        for col in features_list:
            if not pd.api.types.is_numeric_dtype(X_sample[col]):
                codes, uniques = pd.factorize(X_sample[col])
                cat_maps[col] = uniques
                X_numeric[col] = codes

        def pred_fn(arr: np.ndarray):
            batch = pd.DataFrame(arr, columns=features_list)
            for col, uniques in cat_maps.items():
                idx = batch[col].round().astype(int).clip(0, len(uniques) - 1)
                batch[col] = uniques[idx]
            pred = model.predict(h2o.H2OFrame(batch)).as_data_frame()
            if "predict" in pred.columns and len(pred.columns) == 1:
                return pred["predict"].astype(float).values
            prob_cols = [c for c in pred.columns if c != "predict"]
            return pred[prob_cols[-1]].astype(float).values if prob_cols else pred["predict"].astype(float).values

        n_evals = min(20 * len(features_list) + 1, 300)
        explainer = shap.PermutationExplainer(pred_fn, X_numeric.values.astype(float), max_evals=n_evals)
        shap_result = explainer(X_numeric.values.astype(float), max_evals=n_evals)

        samples = []
        preds = model.predict(h2o.H2OFrame(X_sample)).as_data_frame()["predict"]
        for i in range(min(10, len(X_sample))):
            sample_vals = {}
            for j, f in enumerate(features_list):
                sv = float(shap_result.values[i, j])
                sample_vals[f] = 0.0 if np.isnan(sv) or np.isinf(sv) else sv
            samples.append({
                "features": {k: (v.item() if hasattr(v, "item") else v) for k, v in X_sample.iloc[i].to_dict().items()},
                "shap_values": sample_vals,
                "base_value": 0.0,
                "prediction": float(preds.iloc[i]) if pd.api.types.is_numeric_dtype(preds) else 0.0,
            })

        mean_shap = {}
        for j, f in enumerate(features_list):
            vals = [float(v) for v in shap_result.values[:, j]]
            mav = float(np.mean(np.abs(vals)))
            mean_shap[f] = 0.0 if np.isnan(mav) or np.isinf(mav) else mav

        return {
            "features": features_list,
            "mean_abs_shap": [{"feature": k, "value": v} for k, v in sorted(mean_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:30]],
            "samples": samples,
        }

    # ---------------------------------------------------------------- export
    def serving_export_files(self, model_name, model_path=None) -> dict:
        # Fetches the MOJO + h2o-genmodel.jar from the live cluster lazily,
        # right now, only for this one model being exported — NOT during
        # training for every leaderboard entry (H2O AutoML leaderboards
        # routinely run 50-60+ models deep; downloading a MOJO for all of
        # them would multiply training's I/O cost for models nobody exports).
        # Saved into model_path under fixed names so the static
        # Dockerfile/serve.py templates below don't need to know H2O's own
        # generated model_id string. The router calls this before copying
        # model_path into the export bundle (see routers/training.py), so
        # these files are already on disk by the time that copy happens.
        if model_path:
            h2o = _connect()
            model = h2o.get_model(model_name)
            mojo_path = model.download_mojo(path=model_path, get_genmodel_jar=True)
            fixed_mojo_path = os.path.join(model_path, "model.zip")
            if mojo_path != fixed_mojo_path:
                os.replace(mojo_path, fixed_mojo_path)

        # Scores via the MOJO ("model.zip") + h2o-genmodel.jar fetched above
        # — using hex.genmodel.tools.PredictCsv, H2O's own bundled
        # standalone-scoring CLI. No h2o.init() cluster, no h2o Python
        # package, no /data volume: confirmed empirically at ~0.1s per
        # invocation (vs. several seconds for embedded h2o.init()).
        serve_py = '''"""Minimal FastAPI server for an H2O model exported from Sight2Insight.

Scores through the MOJO directly via H2O's own hex.genmodel.tools.PredictCsv
CLI (bundled in h2o-genmodel.jar) — just a JVM invocation per request, no
embedded H2O cluster and no h2o Python package needed.
"""
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_DIR = Path("/app/model")
GENMODEL_JAR = MODEL_DIR / "h2o-genmodel.jar"
MOJO_PATH = MODEL_DIR / "model.zip"

app = FastAPI(title="{model_name} (exported)")


class PredictRequest(BaseModel):
    data: list[dict]


def _score(df: pd.DataFrame) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "input.csv"
        out_path = Path(tmp) / "output.csv"
        df.to_csv(in_path, index=False)
        result = subprocess.run(
            ["java", "-cp", str(GENMODEL_JAR), "hex.genmodel.tools.PredictCsv",
             "--mojo", str(MOJO_PATH), "--input", str(in_path), "--output", str(out_path), "--decimal"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"PredictCsv failed: {{result.stderr}}")
        return pd.read_csv(out_path)


@app.post("/predict")
def predict(body: PredictRequest):
    df = pd.DataFrame(body.data)
    try:
        pred = _score(df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    result = {{"predictions": pred["predict"].tolist()}}
    prob_cols = [c for c in pred.columns if c != "predict"]
    if prob_cols:
        result["probabilities"] = pred[prob_cols].to_dict(orient="records")
    return result


@app.get("/health")
def health():
    return {{"status": "ok", "model": "{model_name}"}}
'''.format(model_name=model_name)

        # eclipse-temurin:17-jre-jammy, not python:3.12-slim + apt's JRE —
        # H2O only supports Java 8-17 (confirmed: Debian bookworm's default
        # JRE resolves to 21 and breaks h2o.init() elsewhere in this app);
        # keeping the same known-good Java version here for the genmodel jar.
        dockerfile = """FROM eclipse-temurin:17-jre-jammy
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \\
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt
COPY model/ /app/model/
COPY serve.py /app/serve.py
EXPOSE 8080
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
"""
        requirements = "fastapi\nuvicorn[standard]\npandas\n"
        readme = f"""# {model_name} — standalone deployment bundle (H2O)

Exported from Sight2Insight. Contains the model's MOJO (`model.zip`) and
H2O's `h2o-genmodel.jar`, plus a minimal FastAPI server that shells out to
`hex.genmodel.tools.PredictCsv` (bundled in the jar) to score each request.

No H2O cluster, no `h2o` Python package, no `/data` volume — just a JVM.
Cold start is sub-second per request (measured against a live MOJO).

## Build & run

```bash
docker build -t {model_name.lower()}-serve .
docker run -p 8080:8080 {model_name.lower()}-serve
```
"""
        return {
            "serve.py": serve_py,
            "Dockerfile": dockerfile,
            "requirements.txt": requirements,
            "README.md": readme,
        }
