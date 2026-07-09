from uuid import UUID

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import Dataset, ModelRecord
from app.schemas.schemas import TimeSeriesTrainRequest
from app.tasks import train_timeseries_task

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

    dataset.target_column = body.target_column
    dataset.problem_type = "timeseries"
    dataset.status = "processing"
    dataset.error_message = None
    await db.commit()

    train_timeseries_task.delay(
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
    )

    return {"message": "Training started", "dataset_id": str(body.dataset_id)}


@router.get("/forecast/{model_id}")
def get_forecast(model_id: UUID):
    """Forecast forward from the end of the model's own training data, for
    charting historical values next to the prediction (with confidence band)."""
    # Sync handler: offloaded to a threadpool (blocking AutoGluon inference).
    from app.database import SyncSession
    from app.services.file_service import load_full_data
    from app.services.timeseries_service import prepare_timeseries_data
    from autogluon.timeseries import TimeSeriesPredictor

    session = SyncSession()
    try:
        model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not model or not model.model_path:
            raise HTTPException(status_code=404, detail="Model not found")

        dataset = session.query(Dataset).filter(Dataset.id == model.dataset_id).first()
        if not dataset or not dataset.timeseries_config:
            raise HTTPException(status_code=400, detail="This model is not a time-series model")

        cfg = dataset.timeseries_config
        df = load_full_data(dataset.file_path)
        ts_df = prepare_timeseries_data(df, cfg["timestamp_column"], cfg.get("item_id_column"))

        predictor = TimeSeriesPredictor.load(model.model_path)
        forecast = predictor.predict(ts_df, model=model.model_name)

        history_points = 60
        historical: dict = {}
        for item_id in ts_df.item_ids:
            series = ts_df.loc[item_id].tail(history_points)
            historical[str(item_id)] = {
                "timestamps": [t.isoformat() for t in series.index],
                "values": [float(v) if pd.notna(v) else None for v in series[dataset.target_column]],
            }

        forecasts: dict = {}
        for item_id in forecast.item_ids:
            series = forecast.loc[item_id]
            entry = {
                "timestamps": [t.isoformat() for t in series.index],
                "mean": [float(v) for v in series["mean"]],
            }
            if "0.1" in series.columns and "0.9" in series.columns:
                entry["low"] = [float(v) for v in series["0.1"]]
                entry["high"] = [float(v) for v in series["0.9"]]
            forecasts[str(item_id)] = entry

        return {
            "model_name": model.model_name,
            "target_column": dataset.target_column,
            "item_ids": [str(i) for i in ts_df.item_ids],
            "historical": historical,
            "forecasts": forecasts,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()
