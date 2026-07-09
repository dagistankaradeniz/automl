import uuid
import os, shutil, json, tempfile
from uuid import UUID
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import Dataset, ModelRecord, TrainingStatus, Project
from app.schemas.schemas import TrainRequest, ModelResponse, ModelUpdate, LeaderboardEntry, ChampionSelect, CompareRequest
from app.tasks import train_models_task
from app.config import settings

router = APIRouter(prefix="/api/training", tags=["training"])


@router.post("/start")
async def start_training(body: TrainRequest, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == body.dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    dataset.target_column = body.target_column
    dataset.problem_type = body.problem_type
    dataset.status = "processing"
    dataset.error_message = None
    await db.commit()

    train_models_task.delay(
        str(body.dataset_id),
        body.target_column,
        body.problem_type,
        body.time_limit or 3600,
        body.metric or "auto",
        body.presets or "medium_quality",
        body.hyperparameters,
        body.notes,
        body.tags,
        body.version,
        body.drop_missing_target,
    )

    return {"message": "Training started", "dataset_id": str(body.dataset_id)}


@router.get("/models/{project_id}", response_model=list[ModelResponse])
async def list_models(project_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(ModelRecord)
        .where(ModelRecord.project_id == project_id)
        .order_by(ModelRecord.leaderboard_rank)
    )
    return result.scalars().all()


@router.put("/models/{model_id}")
async def update_model(model_id: UUID, body: ModelUpdate, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(ModelRecord).where(ModelRecord.id == model_id))
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    if body.notes is not None:
        model.notes = body.notes
    if body.tags is not None:
        model.tags = body.tags
    if body.model_status is not None:
        model.model_status = body.model_status
    await db.commit()
    return {"message": "Model updated"}


@router.get("/models/{model_id}/download")
async def download_model(model_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(ModelRecord).where(ModelRecord.id == model_id))
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    if not model.model_path or not os.path.isdir(model.model_path):
        raise HTTPException(status_code=400, detail="Model files not found on disk")

    zip_path = f"{model.model_path}.zip"
    shutil.make_archive(model.model_path, 'zip', model.model_path)

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"{model.model_name.replace('/', '_')}.zip",
    )


_SERVE_PY_TEMPLATE = '''"""Minimal FastAPI server for a model exported from Sight2Insight."""
from fastapi import FastAPI
from pydantic import BaseModel
from autogluon.tabular import TabularPredictor

MODEL_PATH = "/app/model"
MODEL_NAME = {model_name!r}

predictor = TabularPredictor.load(MODEL_PATH, require_version_match=False)

app = FastAPI(title="{model_name} (exported)")


class PredictRequest(BaseModel):
    data: list[dict]


@app.post("/predict")
def predict(body: PredictRequest):
    import pandas as pd
    df = pd.DataFrame(body.data)
    preds = predictor.predict(df, model=MODEL_NAME)
    result = {{"predictions": preds.tolist()}}
    if predictor.problem_type in ("binary", "multiclass"):
        try:
            proba = predictor.predict_proba(df, model=MODEL_NAME)
            result["probabilities"] = proba.to_dict(orient="records")
        except Exception:
            pass
    return result


@app.get("/health")
def health():
    return {{"status": "ok", "model": MODEL_NAME}}
'''

_DOCKERFILE_TEMPLATE = """FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libpq-dev \\
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY model/ /app/model/
COPY serve.py /app/serve.py
EXPOSE 8080
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
"""

_REQUIREMENTS_TEMPLATE = "fastapi\nuvicorn[standard]\nautogluon.tabular\npandas\n"

_DOCKER_README_TEMPLATE = """# {model_name} — standalone deployment bundle

Exported from Sight2Insight. Contains the trained model plus a minimal
FastAPI server (`serve.py`) that loads it and exposes `/predict`.

## Build & run

```bash
docker build -t {safe_name}-serve .
docker run -p 8080:8080 {safe_name}-serve
```

## Call it

```bash
curl -X POST http://localhost:8080/predict \\
  -H "Content-Type: application/json" \\
  -d '{{"data": [{{"feature1": 1, "feature2": "a"}}]}}'
```

Field names must match the columns this model was trained on.
"""

_ONNX_README_TEMPLATE = """# {model_name} — ONNX export

Exported from Sight2Insight via AutoGluon's `.compile(compiler="onnx")`.

AutoGluon only supports ONNX conversion for RandomForest, ExtraTrees, and
NeuralNetTorch-family models — if you're reading this, `{model_name}` was one
of those. Load `model.onnx` with any ONNX Runtime (onnxruntime, ONNX.js,
etc.) — column order must match what the model was trained on.
"""


def _write_export_zip(bundle_dir: str, zip_base: str) -> str:
    if os.path.isdir(bundle_dir):
        shutil.rmtree(bundle_dir)
    os.makedirs(bundle_dir)
    return bundle_dir


@router.get("/models/{model_id}/export/dockerfile")
async def export_dockerfile(model_id: UUID, db: AsyncSession = Depends(get_db)):
    """Standalone deployment bundle: the trained model + a minimal FastAPI
    server + Dockerfile, so it can run outside this app entirely."""
    result = await db.execute(select(ModelRecord).where(ModelRecord.id == model_id))
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    if not model.model_path or not os.path.isdir(model.model_path):
        raise HTTPException(status_code=400, detail="Model files not found on disk")

    safe_name = model.model_name.replace("/", "_")
    export_dir = os.path.join(settings.model_dir, "_exports")
    os.makedirs(export_dir, exist_ok=True)
    bundle_dir = _write_export_zip(os.path.join(export_dir, f"{model_id}_docker"), "")

    shutil.copytree(model.model_path, os.path.join(bundle_dir, "model"))
    with open(os.path.join(bundle_dir, "serve.py"), "w") as f:
        f.write(_SERVE_PY_TEMPLATE.format(model_name=model.model_name))
    with open(os.path.join(bundle_dir, "Dockerfile"), "w") as f:
        f.write(_DOCKERFILE_TEMPLATE)
    with open(os.path.join(bundle_dir, "requirements.txt"), "w") as f:
        f.write(_REQUIREMENTS_TEMPLATE)
    with open(os.path.join(bundle_dir, "README.md"), "w") as f:
        f.write(_DOCKER_README_TEMPLATE.format(model_name=model.model_name, safe_name=safe_name.lower()))

    zip_base = os.path.join(export_dir, f"{model_id}_docker_export")
    shutil.make_archive(zip_base, "zip", bundle_dir)

    return FileResponse(
        f"{zip_base}.zip",
        media_type="application/zip",
        filename=f"{safe_name}_docker_export.zip",
    )


@router.get("/models/{model_id}/export/onnx")
def export_onnx(model_id: UUID):
    """Best-effort ONNX export. AutoGluon only actually converts a subset of
    model types (RandomForest, ExtraTrees, NeuralNetTorch) — it silently
    no-ops for everything else rather than raising, so this checks for real
    .onnx output on disk and returns a clear error if none was produced."""
    # Sync handler: offloaded to a threadpool (blocking AutoGluon compile).
    from app.database import SyncSession
    from autogluon.tabular import TabularPredictor

    session = SyncSession()
    try:
        model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not model or not model.model_path or not os.path.isdir(model.model_path):
            raise HTTPException(status_code=404, detail="Model not found")

        predictor = TabularPredictor.load(model.model_path)
        model_name = model.model_name
        if model_name not in predictor.model_names():
            raise HTTPException(status_code=400, detail=f"'{model_name}' is not a model in this training run")

        try:
            predictor.compile(
                models=[model_name],
                with_ancestors=False,
                compiler_configs={model_name: {"compiler": "onnx"}},
            )
        except Exception:
            pass  # AutoGluon usually no-ops rather than raising; the check below is authoritative.

        onnx_files = list(Path(model.model_path, "models", model_name).rglob("*.onnx"))
        if not onnx_files:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"ONNX export isn't supported for '{model_name}'. AutoGluon only converts "
                    "RandomForest, ExtraTrees, and NeuralNetTorch models to ONNX — tree-boosting "
                    "models (CatBoost/LightGBM/XGBoost) and ensembles (WeightedEnsemble) aren't "
                    "supported. Try the Dockerfile or AutoGluon bundle export instead."
                ),
            )

        safe_name = model_name.replace("/", "_")
        export_dir = os.path.join(settings.model_dir, "_exports")
        os.makedirs(export_dir, exist_ok=True)
        bundle_dir = _write_export_zip(os.path.join(export_dir, f"{model_id}_onnx"), "")
        for f in onnx_files:
            shutil.copy(f, bundle_dir)
        with open(os.path.join(bundle_dir, "README.md"), "w") as f:
            f.write(_ONNX_README_TEMPLATE.format(model_name=model_name))

        zip_base = os.path.join(export_dir, f"{model_id}_onnx_export")
        shutil.make_archive(zip_base, "zip", bundle_dir)

        return FileResponse(
            f"{zip_base}.zip",
            media_type="application/zip",
            filename=f"{safe_name}_onnx_export.zip",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@router.get("/leaderboard/{project_id}")
async def get_leaderboard(project_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(ModelRecord)
        .where(ModelRecord.project_id == project_id)
        .order_by(ModelRecord.leaderboard_rank)
    )
    models = result.scalars().all()

    # Feature-importance/SHAP/cohort/compare/ONNX-export all assume a
    # TabularPredictor — the frontend needs to know which rows are
    # time-series models (a different predictor class) so it can hide those
    # actions instead of letting them 500.
    ds_result = await db.execute(
        select(Dataset.id, Dataset.problem_type).where(Dataset.project_id == project_id)
    )
    ts_dataset_ids = {row[0] for row in ds_result.all() if row[1] == "timeseries"}

    result_list = []
    for m in models:
        metrics = m.metrics or {}
        result_list.append({
            "model_id": str(m.id),
            "model_name": m.model_name,
            "score": metrics.get("test_score", metrics.get("val_score")),
            "metric": metrics.get("eval_metric", "score"),
            "greater_is_better": metrics.get("greater_is_better", True),
            "time_fit": m.training_time_seconds,
            "status": m.status,
            "rank": m.leaderboard_rank,
            "notes": m.notes,
            "tags": m.tags,
            "version": m.version,
            "is_timeseries": m.dataset_id in ts_dataset_ids,
        })
    return result_list


@router.get("/leaderboard/{project_id}/feature-importance/{model_id}")
def get_feature_importance(project_id: UUID, model_id: UUID):
    # Sync handler: FastAPI runs it in a threadpool so the heavy, blocking
    # AutoGluon load + inference below never stalls the async event loop.
    from app.database import SyncSession
    session = SyncSession()
    try:
        model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not model or not model.model_path:
            raise HTTPException(status_code=404, detail="Model not found")

        from autogluon.tabular import TabularPredictor
        import pandas as pd
        import numpy as np

        predictor = TabularPredictor.load(model.model_path)
        if not predictor._learner.is_fit:
            raise HTTPException(status_code=400, detail="Model learner not fit")

        from app.services.file_service import load_full_data
        dataset = session.query(Dataset).filter(Dataset.id == model.dataset_id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")

        df = load_full_data(dataset.file_path)
        target = dataset.target_column
        # feature_importance() computes *permutation* importance, so it needs the
        # label column present to score against — pass the full frame, not X.
        # Rows with a missing target would break scoring, so drop them first.
        if target and target in df.columns:
            df = df[df[target].notna()]
        if df.empty:
            raise HTTPException(status_code=400, detail="No rows with a valid target to compute importance")

        importances = predictor.feature_importance(df, silent=True, time_limit=120)
        features = []
        for _, row in importances.iterrows():
            features.append({
                "feature": row.name,
                "importance": float(row["importance"]) if not pd.isna(row["importance"]) else 0,
                "stddev": float(row["stddev"]) if not pd.isna(row["stddev"]) else 0,
                "p_value": float(row["p_value"]) if "p_value" in row and not pd.isna(row["p_value"]) else None,
            })
        features.sort(key=lambda f: abs(f["importance"]), reverse=True)
        return {"features": features[:50]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@router.get("/leaderboard/{project_id}/visualizations/{model_id}")
def get_model_visualizations(project_id: UUID, model_id: UUID):
    # Sync handler: offloaded to a threadpool (heavy matplotlib + inference).
    from app.database import SyncSession
    import base64, io
    session = SyncSession()
    try:
        model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not model or not model.model_path:
            raise HTTPException(status_code=404, detail="Model not found")

        from autogluon.tabular import TabularPredictor
        import pandas as pd
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        predictor = TabularPredictor.load(model.model_path)

        from app.services.file_service import load_full_data
        dataset = session.query(Dataset).filter(Dataset.id == model.dataset_id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")

        df = load_full_data(dataset.file_path)
        target = dataset.target_column
        if not target or target not in df.columns:
            raise HTTPException(status_code=400, detail="Target column not found")

        y_true = df[target]
        y_pred = predictor.predict(df.drop(columns=[target]))
        proba = None
        try:
            proba = predictor.predict_proba(df.drop(columns=[target]))
        except Exception:
            pass

        plots = {}

        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
        unique_labels = sorted(y_true.unique())
        if len(unique_labels) <= 10:
            fig, ax = plt.subplots(figsize=(6, 5))
            cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(l) for l in unique_labels])
            disp.plot(ax=ax, cmap='Blues')
            ax.set_title("Confusion Matrix")
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            plots['confusion_matrix'] = base64.b64encode(buf.getvalue()).decode()
            plt.close(fig)

            if proba is not None and len(unique_labels) == 2:
                fig, ax = plt.subplots(figsize=(6, 5))
                pos_col = [c for c in proba.columns if c != unique_labels[0]][0]
                fpr, tpr, _ = roc_curve(y_true == unique_labels[1], proba[pos_col])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
                ax.plot([0, 1], [0, 1], 'k--')
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curve")
                ax.legend()
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight')
                plots['roc_curve'] = base64.b64encode(buf.getvalue()).decode()
                plt.close(fig)

        if target and pd.api.types.is_numeric_dtype(df[target]):
            fig, ax = plt.subplots(figsize=(6, 4))
            residuals = y_true.astype(float) - y_pred.astype(float)
            ax.scatter(y_pred.astype(float), residuals, alpha=0.3)
            ax.axhline(y=0, color='r', linestyle='--')
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Residuals")
            ax.set_title("Residual Plot")
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            plots['residual_plot'] = base64.b64encode(buf.getvalue()).decode()
            plt.close(fig)

        return {"plots": plots}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@router.get("/leaderboard/{project_id}/cohort-analysis/{model_id}")
def get_cohort_analysis(project_id: UUID, model_id: UUID):
    """Slice this model's actual performance (accuracy/MAE) by each
    low-cardinality column in its training dataset, flagging subgroups that
    perform meaningfully worse than the overall average. Complements
    bias_service.run_bias_detection (which screens raw data pre-training) by
    checking what the trained model actually does."""
    # Sync handler: offloaded to a threadpool (blocking AutoGluon inference).
    from app.database import SyncSession
    from app.services.file_service import load_full_data
    from app.services.prediction_service import predict_over_dataset
    from app.services.preprocessing_service import load_excluded_features
    from app.services.bias_service import run_cohort_analysis

    session = SyncSession()
    try:
        model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not model or not model.model_path:
            raise HTTPException(status_code=404, detail="Model not found")

        dataset = session.query(Dataset).filter(Dataset.id == model.dataset_id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")
        target = dataset.target_column
        if not target:
            raise HTTPException(status_code=400, detail="Dataset has no target column")

        df = load_full_data(dataset.file_path)
        if target not in df.columns:
            raise HTTPException(status_code=400, detail="Target column not found in dataset")
        df = df[df[target].notna()].reset_index(drop=True)
        if df.empty:
            raise HTTPException(status_code=400, detail="No rows with a valid target to analyze")

        max_rows = 10000
        df_used = df.head(max_rows)

        _, rows = predict_over_dataset(model.model_path, df_used, target_column=target, limit=max_rows, model_name=model.model_name)
        y_pred = [r["prediction"] for r in rows]

        # Ask AutoGluon directly rather than trusting dataset.problem_type —
        # that field can hold either the coarse "classification"/"regression"
        # the user picked or AutoGluon's internal "binary"/"multiclass" label
        # depending on when the model was trained.
        from autogluon.tabular import TabularPredictor
        problem_type = TabularPredictor.load(model.model_path).problem_type
        excluded = load_excluded_features(model.model_path)

        return run_cohort_analysis(df_used, target, y_pred, problem_type, exclude=excluded)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@router.get("/leaderboard/{project_id}/shap/{model_id}")
def get_shap_values(project_id: UUID, model_id: UUID):
    # Sync handler: offloaded to a threadpool (heavy SHAP computation).
    from app.database import SyncSession
    session = SyncSession()
    try:
        model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not model or not model.model_path:
            raise HTTPException(status_code=404, detail="Model not found")

        from autogluon.tabular import TabularPredictor
        import pandas as pd
        import numpy as np
        import shap

        predictor = TabularPredictor.load(model.model_path)

        from app.services.file_service import load_full_data
        dataset = session.query(Dataset).filter(Dataset.id == model.dataset_id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")

        df = load_full_data(dataset.file_path).head(200)
        target = dataset.target_column

        if target and target in df.columns:
            X_raw = df.drop(columns=[target])
        else:
            X_raw = df

        X_preprocessed = predictor._learner.transform_features(X_raw)
        X_sample = X_preprocessed.head(min(50, len(X_preprocessed)))
        features_list = list(X_sample.columns)

        shap_values = None

        model_names = [m for m in predictor._trainer.get_model_names() if 'Ensemble' not in m]
        for mname in model_names:
            try:
                ag_model = predictor._trainer.load_model(mname)
                if hasattr(ag_model, 'model') and hasattr(ag_model.model, 'predict'):
                    explainer = shap.TreeExplainer(ag_model.model, feature_names=features_list)
                    shap_values = explainer(X_sample)
                    break
            except Exception:
                continue

        if shap_values is None:
            try:
                if predictor.problem_type == "regression":
                    pred_fn = predictor.predict
                elif predictor.problem_type == "binary":
                    pred_fn = lambda X: predictor.predict_proba(X).iloc[:, 1]
                else:
                    pred_fn = lambda X: predictor.predict_proba(X).values
                n_evals = min(20 * len(features_list) + 1, 300)
                explainer = shap.PermutationExplainer(pred_fn, X_sample, max_evals=n_evals)
                shap_values = explainer(X_sample, max_evals=n_evals)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"SHAP failed: {str(e)}")

        samples = []
        for i in range(min(10, len(X_sample))):
            sample_vals = {}
            for j, f in enumerate(features_list):
                sv = float(shap_values.values[i, j])
                sample_vals[f] = 0.0 if np.isnan(sv) or np.isinf(sv) else sv
            bv = float(shap_values.base_values[i]) if hasattr(shap_values, 'base_values') and shap_values.base_values is not None else 0.0
            bv = 0.0 if np.isnan(bv) or np.isinf(bv) else bv
            pred = float(predictor.predict(X_raw.iloc[[i]]).iloc[0])
            pred = 0.0 if np.isnan(pred) or np.isinf(pred) else pred
            feat_dict = {}
            for k, v in X_sample.iloc[i].items():
                fv = v.item() if hasattr(v, 'item') else v
                fv = float(fv) if not isinstance(fv, (str, int, float, type(None))) else fv
                if isinstance(fv, float) and (np.isnan(fv) or np.isinf(fv)):
                    fv = 0.0
                feat_dict[k] = fv
            samples.append({
                "features": feat_dict,
                "shap_values": sample_vals,
                "base_value": bv,
                "prediction": pred,
            })

        mean_shap = {}
        for j, f in enumerate(features_list):
            vals = [float(v) for v in shap_values.values[:, j]]
            mav = float(np.mean(np.abs(vals)))
            mean_shap[f] = 0.0 if np.isnan(mav) or np.isinf(mav) else mav

        return {
            "features": features_list,
            "mean_abs_shap": [{"feature": k, "value": v} for k, v in sorted(mean_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:30]],
            "samples": samples,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@router.get("/jobs/{dataset_id}")
async def list_jobs(dataset_id: UUID, db: AsyncSession = Depends(get_db)):
    ds_result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = ds_result.scalar_one_or_none()
    models_result = await db.execute(
        select(ModelRecord)
        .where(ModelRecord.dataset_id == dataset_id)
        .order_by(ModelRecord.created_at.desc())
    )
    models = models_result.scalars().all()
    result_list = []
    for m in models:
        metrics = m.metrics or {}
        result_list.append({
            "id": m.id,
            "model_name": m.model_name,
            "target_column": dataset.target_column if dataset else None,
            "problem_type": dataset.problem_type if dataset else None,
            "status": m.status,
            "best_score": metrics.get("test_score", metrics.get("val_score")),
            "best_metric": metrics.get("eval_metric", "score"),
            "training_time_seconds": m.training_time_seconds,
            "leaderboard_rank": m.leaderboard_rank,
            "notes": m.notes,
            "tags": m.tags,
            "version": m.version,
            "created_at": m.created_at,
        })
    return result_list


@router.get("/preprocessing/{dataset_id}")
async def get_preprocessing(dataset_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {
        "dataset_id": str(dataset_id),
        "target_column": dataset.target_column or "",
        "problem_type": dataset.problem_type or "",
        "preprocessing_config": dataset.preprocessing_config or {},
    }


@router.post("/champion")
async def select_champion(body: ChampionSelect, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(ModelRecord).where(ModelRecord.id.in_(body.model_ids))
    )
    models = result.scalars().all()

    if not models:
        raise HTTPException(status_code=404, detail="No models found")

    project_id = models[0].project_id
    all_result = await db.execute(
        select(ModelRecord).where(ModelRecord.project_id == project_id)
    )
    all_models = all_result.scalars().all()

    for m in all_models:
        if m.id in body.model_ids:
            m.model_status = "champion"
        else:
            m.model_status = "candidate"
    await db.commit()

    return {"message": f"{len(body.model_ids)} model(s) set as champion"}


@router.post("/compare")
def compare_models(body: CompareRequest):
    """A/B evaluation: score the challenger against the current champion (or
    the best-ranked model, if none is set) on the same labeled dataset, using
    real predictions vs. ground truth — not just their original leaderboard
    scores, which may have been computed on different test splits."""
    # Sync handler: offloaded to a threadpool (blocking AutoGluon inference,
    # run twice — once per model).
    from app.database import SyncSession
    from autogluon.tabular import TabularPredictor
    from app.services.file_service import load_full_data
    from app.services.prediction_service import predict_over_dataset
    from app.services.bias_service import compute_prediction_metric

    session = SyncSession()
    try:
        challenger = session.query(ModelRecord).filter(ModelRecord.id == body.challenger_model_id).first()
        if not challenger or not challenger.model_path:
            raise HTTPException(status_code=404, detail="Challenger model not found")

        champion = (
            session.query(ModelRecord)
            .filter(ModelRecord.project_id == challenger.project_id, ModelRecord.model_status == "champion")
            .order_by(ModelRecord.leaderboard_rank.asc())
            .first()
        )
        if not champion:
            champion = (
                session.query(ModelRecord)
                .filter(ModelRecord.project_id == challenger.project_id, ModelRecord.id != challenger.id)
                .order_by(ModelRecord.leaderboard_rank.asc())
                .first()
            )
        if not champion:
            raise HTTPException(status_code=400, detail="No other model in this project to compare against")
        if champion.id == challenger.id:
            raise HTTPException(status_code=400, detail="Challenger is already the champion")

        dataset = session.query(Dataset).filter(Dataset.id == body.source_dataset_id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")
        target = body.target_column or dataset.target_column
        if not target:
            raise HTTPException(status_code=400, detail="Target column required to compute metrics")

        df = load_full_data(dataset.file_path)
        if target not in df.columns:
            raise HTTPException(status_code=400, detail="Target column not found in dataset")
        df = df[df[target].notna()].reset_index(drop=True).head(10000)
        if df.empty:
            raise HTTPException(status_code=400, detail="No rows with a valid target to evaluate on")

        def score(model: ModelRecord) -> dict:
            _, rows = predict_over_dataset(model.model_path, df, target_column=target, limit=len(df), model_name=model.model_name)
            y_pred = [r["prediction"] for r in rows]
            problem_type = TabularPredictor.load(model.model_path).problem_type
            metric = compute_prediction_metric(df[target], y_pred, problem_type)
            return {"model_id": str(model.id), "model_name": model.model_name, **metric}

        champion_result = score(champion)
        challenger_result = score(challenger)

        gib = champion_result["greater_is_better"]
        if champion_result["value"] == challenger_result["value"]:
            winner = "tie"
        elif (challenger_result["value"] > champion_result["value"]) == gib:
            winner = "challenger"
        else:
            winner = "champion"

        return {
            "champion": champion_result,
            "challenger": challenger_result,
            "winner": winner,
            "delta": round(challenger_result["value"] - champion_result["value"], 4),
            "dataset_used": dataset.filename,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()
