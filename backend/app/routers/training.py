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
from app.schemas.schemas import TrainRequest, ModelResponse, ModelUpdate, LeaderboardEntry, ChampionSelect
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


@router.get("/leaderboard/{project_id}")
async def get_leaderboard(project_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(ModelRecord)
        .where(ModelRecord.project_id == project_id)
        .order_by(ModelRecord.leaderboard_rank)
    )
    models = result.scalars().all()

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
