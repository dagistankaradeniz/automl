from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, SyncSession
from app.models.db_models import Dataset, ModelRecord
from app.schemas.schemas import TimeSeriesTrainRequest
from app.tasks import train_timeseries_task
from app.services.automl.registry import LIBRARY_QUEUES, library_meta
from app.services.automl.dispatch import run_op, library_for_project, library_for_project_sync

router = APIRouter(prefix="/api/timeseries", tags=["timeseries"])


@router.post("/start")
async def start_timeseries_training(body: TimeSeriesTrainRequest, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == body.dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if dataset.columns_meta and body.timestamp_column not in dataset.columns_meta:
        raise HTTPException(status_code=400, detail="Timestamp column not found in dataset")
    if dataset.columns_meta and body.item_id_column and body.item_id_column not in dataset.columns_meta:
        raise HTTPException(status_code=400, detail="Item ID column not found in dataset")

    library = await library_for_project(dataset.project_id, db)
    meta = library_meta(library) or {}
    if not meta.get("supports_timeseries"):
        raise HTTPException(
            status_code=400,
            detail=f"{meta.get('display_name', library)} does not support time-series forecasting",
        )

    dataset.target_column = body.target_column
    dataset.problem_type = "timeseries"
    dataset.status = "processing"
    dataset.error_message = None
    await db.commit()

    train_timeseries_task.apply_async(
        args=[
            library,
            str(body.dataset_id),
            body.target_column,
            body.timestamp_column,
            body.item_id_column,
            body.forecast_horizon,
            body.freq,
            body.time_limit or 3600,
            body.metric or "auto",
            body.presets or "medium_quality",
            body.notes,
            body.tags,
            body.version,
        ],
        queue=LIBRARY_QUEUES.get(library, library),
    )

    return {"message": "Training started", "dataset_id": str(body.dataset_id)}


@router.get("/forecast/{model_id}")
def get_forecast(model_id: UUID):
    """Forecast forward from the end of the model's own training data, for
    charting historical values next to the prediction (with confidence band).
    Runs on the project's library worker."""
    session = SyncSession()
    try:
        model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not model or not model.model_path:
            raise HTTPException(status_code=404, detail="Model not found")

        dataset = session.query(Dataset).filter(Dataset.id == model.dataset_id).first()
        if not dataset or not dataset.timeseries_config:
            raise HTTPException(status_code=400, detail="This model is not a time-series model")

        library = library_for_project_sync(model.project_id, session)
        return run_op(library, "forecast", {
            "model_path": model.model_path,
            "file_path": dataset.file_path,
            "timeseries_config": dataset.timeseries_config,
            "model_name": model.model_name,
        })
    finally:
        session.close()
