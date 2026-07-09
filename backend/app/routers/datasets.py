import uuid
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import Dataset, Project
from app.schemas.schemas import DatasetResponse, DatasetPreview
from app.services.file_service import save_upload, preview_data, delete_dataset_artifacts
from app.tasks import process_dataset

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.post("/upload", response_model=DatasetResponse)
async def upload_dataset(
    project_id: str = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    try:
        file_id, file_path, file_size = await save_upload(file)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    result = await db.execute(select(Project).where(Project.id == uuid.UUID(project_id)))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    dataset = Dataset(
        project_id=uuid.UUID(project_id),
        filename=file.filename,
        file_path=file_path,
        file_size_bytes=file_size,
    )
    db.add(dataset)
    await db.commit()
    await db.refresh(dataset)

    process_dataset.delay(str(dataset.id))

    return dataset


@router.get("", response_model=list[DatasetResponse])
async def list_datasets(
    project_id: UUID = Query(...),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Dataset).where(Dataset.project_id == project_id).order_by(Dataset.created_at.desc())
    )
    return result.scalars().all()


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(dataset_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return dataset


@router.get("/{dataset_id}/preview", response_model=DatasetPreview)
async def preview_dataset(dataset_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = preview_data(dataset.file_path)

    return DatasetPreview(
        columns=list(df.columns),
        dtypes={str(k): str(v) for k, v in df.dtypes.items()},
        sample=df.head(50).to_dict(orient="records"),
        stats={
            "row_count": len(df),
            "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        },
    )


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    # Capture the source path before the row is gone; model files live under
    # model_dir/<dataset_id>/. DB cascade removes the child model/prediction rows.
    file_path = dataset.file_path
    await db.delete(dataset)
    await db.commit()
    delete_dataset_artifacts(dataset_id, file_path)
    return {"ok": True}
