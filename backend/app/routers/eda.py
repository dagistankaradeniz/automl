import uuid
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import Dataset
from app.schemas.schemas import EDAResult, PreprocessingConfig, ExcludedFeaturesUpdate
from app.services.eda_service import run_eda
from app.services.bias_service import run_bias_detection
from app.services.file_service import load_full_data
from app.tasks import run_eda_task

router = APIRouter(prefix="/api/eda", tags=["eda"])


@router.post("/run/{dataset_id}", response_model=dict)
async def trigger_eda(dataset_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    run_eda_task.delay(str(dataset.id))
    return {"message": "EDA started", "dataset_id": str(dataset_id)}


@router.get("/results/{dataset_id}", response_model=dict)
async def get_eda_results(dataset_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    if not dataset.eda_results:
        df = load_full_data(dataset.file_path)
        dataset.eda_results = run_eda(df, dataset.target_column)
        dataset.bias_report = run_bias_detection(df, dataset.target_column, dataset.problem_type)
        await db.commit()
    elif not dataset.bias_report:
        # Backfill for datasets whose EDA ran before bias detection existed.
        df = load_full_data(dataset.file_path)
        dataset.bias_report = run_bias_detection(df, dataset.target_column, dataset.problem_type)
        await db.commit()

    return {
        "dataset_id": str(dataset_id),
        "status": dataset.status,
        "target_column": dataset.target_column,
        "problem_type": dataset.problem_type,
        "results": dataset.eda_results,
        "bias_report": dataset.bias_report,
        "excluded_features": dataset.excluded_features or [],
    }


@router.post("/preprocessing")
async def save_preprocessing(body: PreprocessingConfig, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == body.dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    dataset.preprocessing_config = body.operations
    dataset.status = "preprocessed"
    await db.commit()
    return {"message": "Preprocessing config saved", "dataset_id": str(body.dataset_id)}


@router.post("/excluded-features")
async def save_excluded_features(body: ExcludedFeaturesUpdate, db: AsyncSession = Depends(get_db)):
    """Persist which columns to exclude from training (e.g. bias-flagged
    fields). Saved immediately on toggle from the Training Configuration
    dialog, independent of actually starting a run, so the choice survives
    across sessions and is what future training/prediction runs use."""
    result = await db.execute(select(Dataset).where(Dataset.id == body.dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    dataset.excluded_features = body.excluded_features
    await db.commit()
    return {"message": "Excluded features saved", "dataset_id": str(body.dataset_id), "excluded_features": dataset.excluded_features}
