import uuid
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import Dataset
from app.schemas.schemas import EDAResult, PreprocessingConfig
from app.services.eda_service import run_eda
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
        await db.commit()

    return {
        "dataset_id": str(dataset_id),
        "status": dataset.status,
        "target_column": dataset.target_column,
        "problem_type": dataset.problem_type,
        "results": dataset.eda_results,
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
