import os
import io
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse, FileResponse
from starlette.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, SyncSession
from app.models.db_models import ModelRecord, Dataset, Prediction, Vote, ApiKey, PredictionJob
from app.schemas.schemas import (
    PredictRequest, SourcePredictRequest, PredictionResponse, VoteCreate, ChampionPredictRequest,
)
from app.services.automl.registry import LIBRARY_QUEUES
from app.services.automl.dispatch import run_op, library_for_project, library_for_project_sync
from app.auth import require_api_key

router = APIRouter(prefix="/api/predictions", tags=["predictions"])


def _run_source_prediction(body: SourcePredictRequest, limit: int) -> dict:
    """Run a project model over an entire uploaded source dataset.

    Sync handler body (FastAPI offloads the calling endpoint to a threadpool).
    The scoring runs on the project's library worker; this stores one Prediction
    row per scored input row (replacing any previous run for the same source)
    and returns the columns + rows for immediate display.
    """
    session = SyncSession()
    try:
        dataset = session.query(Dataset).filter(Dataset.id == body.source_dataset_id).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="Source dataset not found")

        if body.model_id:
            model = session.query(ModelRecord).filter(ModelRecord.id == body.model_id).first()
        else:
            # Best model = lowest leaderboard rank in the project (nulls sort last).
            model = (
                session.query(ModelRecord)
                .filter(ModelRecord.project_id == dataset.project_id)
                .order_by(ModelRecord.leaderboard_rank.asc())
                .first()
            )
        if not model or not model.model_path or not os.path.isdir(model.model_path):
            raise HTTPException(status_code=400, detail="No trained model available for this project")

        library = library_for_project_sync(dataset.project_id, session)
        target = body.target_column or dataset.target_column
        result = run_op(library, "predict_source", {
            "model_path": model.model_path,
            "file_path": dataset.file_path,
            "target_column": target,
            "limit": limit,
            "model_name": model.model_name,
        })
        columns, rows = result["columns"], result["rows"]

        # A source is scored once; replace any earlier run so history/detail
        # reflect the latest model choice.
        session.query(Prediction).filter(
            Prediction.source_dataset_id == body.source_dataset_id
        ).delete()

        display = []
        for r in rows:
            pr = Prediction(
                model_id=model.id,
                source_dataset_id=body.source_dataset_id,
                input_data=r["input"],
                prediction={"prediction": r["prediction"]},
                prediction_probability=r["probability"],
            )
            session.add(pr)
            session.flush()
            display.append({**r["input"], "prediction": r["prediction"], "id": str(pr.id)})

        session.commit()
        return {
            "columns": list(columns) + ["prediction"],
            "predictions": display,
            "model_name": model.model_name,
            "count": len(display),
        }
    except HTTPException:
        raise
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        session.close()


@router.post("/predict")
def make_prediction(body: SourcePredictRequest):
    return _run_source_prediction(body, limit=1000)


# --------------------------------------------------------------------------- #
# Batch scoring: async jobs for large files, streamed to disk with progress.
# --------------------------------------------------------------------------- #

def _job_dict(job: PredictionJob) -> dict:
    total = job.total_rows or 0
    progress = round(job.processed_rows / total * 100, 1) if total else 0.0
    return {
        "id": str(job.id),
        "project_id": str(job.project_id),
        "source_dataset_id": str(job.source_dataset_id),
        "source_filename": job.source_filename,
        "model_name": job.model_name,
        "status": job.status,
        "total_rows": job.total_rows,
        "processed_rows": job.processed_rows,
        "progress": progress,
        "error_message": job.error_message,
        "has_result": bool(job.result_path),
        "created_at": job.created_at.isoformat() if job.created_at else None,
    }


@router.post("/batch")
async def start_batch(body: SourcePredictRequest, db: AsyncSession = Depends(get_db)):
    dataset = (
        await db.execute(select(Dataset).where(Dataset.id == body.source_dataset_id))
    ).scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Source dataset not found")

    if body.model_id:
        model = (
            await db.execute(select(ModelRecord).where(ModelRecord.id == body.model_id))
        ).scalar_one_or_none()
    else:
        model = (
            await db.execute(
                select(ModelRecord)
                .where(ModelRecord.project_id == dataset.project_id)
                .order_by(ModelRecord.leaderboard_rank.asc())
            )
        ).scalars().first()
    if not model:
        raise HTTPException(status_code=400, detail="No trained model available for this project")

    job = PredictionJob(
        project_id=dataset.project_id,
        source_dataset_id=body.source_dataset_id,
        model_id=model.id,
        model_name=model.model_name,
        source_filename=dataset.filename,
        target_column=body.target_column or dataset.target_column,
        status="pending",
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    library = await library_for_project(dataset.project_id, db)
    from app.tasks import batch_score_task
    batch_score_task.apply_async(args=[library, str(job.id)], queue=LIBRARY_QUEUES.get(library, library))

    return _job_dict(job)


@router.get("/batch/list/{project_id}")
async def list_batch_jobs(project_id: UUID, db: AsyncSession = Depends(get_db)):
    rows = (
        await db.execute(
            select(PredictionJob)
            .where(PredictionJob.project_id == project_id)
            .order_by(PredictionJob.created_at.desc())
            .limit(50)
        )
    ).scalars().all()
    return [_job_dict(j) for j in rows]


@router.get("/batch/status/{job_id}")
async def batch_job_status(job_id: UUID, db: AsyncSession = Depends(get_db)):
    job = (
        await db.execute(select(PredictionJob).where(PredictionJob.id == job_id))
    ).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_dict(job)


@router.get("/batch/download/{job_id}")
async def download_batch_result(job_id: UUID, db: AsyncSession = Depends(get_db)):
    job = (
        await db.execute(select(PredictionJob).where(PredictionJob.id == job_id))
    ).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.result_path or not os.path.isfile(job.result_path):
        raise HTTPException(status_code=400, detail="Result not ready")
    return FileResponse(
        job.result_path,
        media_type="text/csv",
        filename=f"batch_predictions_{str(job.id)[:8]}.csv",
    )


@router.get("/detail/{source_id}")
async def get_prediction_detail(source_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Prediction)
        .where(Prediction.source_dataset_id == source_id)
        .order_by(Prediction.created_at)
    )
    preds = result.scalars().all()
    if not preds:
        return {"predictions": {"columns": [], "predictions": []}}

    columns = list((preds[0].input_data or {}).keys()) + ["prediction"]
    rows = [
        {**(p.input_data or {}), "prediction": (p.prediction or {}).get("prediction"), "id": str(p.id)}
        for p in preds
    ]
    return {"predictions": {"columns": columns, "predictions": rows}}


@router.get("/download/{source_id}")
async def download_predictions(source_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Prediction)
        .where(Prediction.source_dataset_id == source_id)
        .order_by(Prediction.created_at)
    )
    preds = result.scalars().all()
    if not preds:
        raise HTTPException(status_code=404, detail="No predictions for this source")

    rows = [{**(p.input_data or {}), "prediction": (p.prediction or {}).get("prediction")} for p in preds]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=predictions_{str(source_id)[:8]}.csv"},
    )


@router.post("/external/predict")
async def external_predict(
    body: PredictRequest,
    db: AsyncSession = Depends(get_db),
    api_key: ApiKey = Depends(require_api_key),
):
    """Programmatic single-payload inference authenticated with an API key.

    The key is scoped to a project, so callers may only invoke models that
    belong to that project.
    """
    result = await db.execute(select(ModelRecord).where(ModelRecord.id == body.model_id))
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    if model.project_id != api_key.project_id:
        raise HTTPException(status_code=403, detail="API key not authorized for this model")
    if not model.model_path:
        raise HTTPException(status_code=400, detail="Model path not set")

    library = await library_for_project(model.project_id, db)
    results = await run_in_threadpool(run_op, library, "predict", {
        "model_path": model.model_path, "data": body.data, "model_name": model.model_name,
    })

    return [
        {"input": r["input"], "prediction": r["prediction"], "probability": r.get("probability")}
        for r in results
    ]


@router.post("/external/champion")
async def external_predict_champion(
    body: ChampionPredictRequest,
    db: AsyncSession = Depends(get_db),
    api_key: ApiKey = Depends(require_api_key),
):
    """Stable serving endpoint: always scores whichever model is currently
    the project's champion (falling back to the best-ranked model if none is
    explicitly marked). The URL and auth never change when you promote a new
    champion — callers never need to track a model_id.
    """
    result = await db.execute(
        select(ModelRecord)
        .where(ModelRecord.project_id == api_key.project_id, ModelRecord.model_status == "champion")
        .order_by(ModelRecord.leaderboard_rank.asc())
    )
    model = result.scalars().first()
    if not model:
        result = await db.execute(
            select(ModelRecord)
            .where(ModelRecord.project_id == api_key.project_id)
            .order_by(ModelRecord.leaderboard_rank.asc())
        )
        model = result.scalars().first()
    if not model or not model.model_path:
        raise HTTPException(status_code=404, detail="No trained model available for this project")

    library = await library_for_project(api_key.project_id, db)
    results = await run_in_threadpool(run_op, library, "predict", {
        "model_path": model.model_path, "data": body.data, "model_name": model.model_name,
    })

    return {
        "model_id": str(model.id),
        "model_name": model.model_name,
        "is_champion": model.model_status == "champion",
        "predictions": [
            {"input": r["input"], "prediction": r["prediction"], "probability": r.get("probability")}
            for r in results
        ],
    }


@router.get("", response_model=list[PredictionResponse])
async def list_predictions(
    model_id: UUID = Query(...),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Prediction)
        .where(Prediction.model_id == model_id)
        .order_by(Prediction.created_at.desc())
        .limit(100)
    )
    return result.scalars().all()


@router.get("/history/{project_id}")
async def list_prediction_history(project_id: UUID, db: AsyncSession = Depends(get_db)):
    models = (
        await db.execute(select(ModelRecord).where(ModelRecord.project_id == project_id))
    ).scalars().all()
    model_by_id = {m.id: m for m in models}
    if not model_by_id:
        return []

    preds = (
        await db.execute(
            select(Prediction)
            .where(Prediction.model_id.in_(list(model_by_id.keys())))
            .order_by(Prediction.created_at.desc())
        )
    ).scalars().all()

    src_ids = {p.source_dataset_id for p in preds if p.source_dataset_id}
    filenames: dict = {}
    if src_ids:
        ds_rows = (
            await db.execute(select(Dataset.id, Dataset.filename).where(Dataset.id.in_(src_ids)))
        ).all()
        filenames = {r[0]: r[1] for r in ds_rows}

    # One entry per prediction run (grouped by the source it scored).
    jobs: dict = {}
    for p in preds:
        key = str(p.source_dataset_id) if p.source_dataset_id else str(p.id)
        if key in jobs:
            jobs[key]["count"] += 1
            continue
        m = model_by_id.get(p.model_id)
        jobs[key] = {
            "id": key,
            "source_dataset_id": str(p.source_dataset_id) if p.source_dataset_id else None,
            "source_filename": filenames.get(p.source_dataset_id),
            "model_name": m.model_name if m else None,
            "status": "completed",
            "created_at": p.created_at.isoformat(),
            "count": 1,
        }
    return list(jobs.values())


@router.post("/vote")
async def vote_prediction(body: VoteCreate, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Prediction).where(Prediction.id == body.prediction_id))
    pred = result.scalar_one_or_none()
    if not pred:
        raise HTTPException(status_code=404, detail="Prediction not found")

    vote = Vote(prediction_id=body.prediction_id, label=body.label)
    db.add(vote)
    await db.commit()
    await db.refresh(vote)
    return vote
