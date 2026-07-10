import os, shutil
from uuid import UUID
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, SyncSession
from app.models.db_models import Dataset, ModelRecord, Project
from app.schemas.schemas import TrainRequest, ModelResponse, ModelUpdate, ChampionSelect, CompareRequest
from app.tasks import train_models_task
from app.config import settings
from app.services.automl.registry import LIBRARY_QUEUES, library_meta
from app.services.automl.dispatch import run_op, library_for_project, library_for_project_sync

router = APIRouter(prefix="/api/training", tags=["training"])


@router.post("/start")
async def start_training(body: TrainRequest, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == body.dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    library = await library_for_project(dataset.project_id, db)

    dataset.target_column = body.target_column
    dataset.problem_type = body.problem_type
    dataset.status = "processing"
    dataset.error_message = None
    await db.commit()

    train_models_task.apply_async(
        args=[
            library,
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
        ],
        queue=LIBRARY_QUEUES.get(library, library),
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
    # Pure filesystem op — the API mounts the shared data volume, so this needs
    # no ML library and doesn't dispatch to a worker.
    result = await db.execute(select(ModelRecord).where(ModelRecord.id == model_id))
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    if not model.model_path or not os.path.isdir(model.model_path):
        raise HTTPException(status_code=400, detail="Model files not found on disk")

    zip_path = f"{model.model_path}.zip"
    shutil.make_archive(model.model_path, "zip", model.model_path)

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"{model.model_name.replace('/', '_')}.zip",
    )


@router.get("/models/{model_id}/export/dockerfile")
async def export_dockerfile(model_id: UUID, db: AsyncSession = Depends(get_db)):
    """Standalone deployment bundle: the trained model + a minimal serving
    app + Dockerfile. The model-dir copy and zip are pure filesystem (API
    side); the library-specific serving code comes from the worker."""
    result = await db.execute(select(ModelRecord).where(ModelRecord.id == model_id))
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    if not model.model_path or not os.path.isdir(model.model_path):
        raise HTTPException(status_code=400, detail="Model files not found on disk")

    library = await library_for_project(model.project_id, db)
    files = await run_in_threadpool(
        run_op, library, "serving_export_files",
        {"model_name": model.model_name, "model_path": model.model_path},
    )

    safe_name = model.model_name.replace("/", "_")
    export_dir = os.path.join(settings.model_dir, "_exports")
    os.makedirs(export_dir, exist_ok=True)
    bundle_dir = os.path.join(export_dir, f"{model_id}_docker")
    if os.path.isdir(bundle_dir):
        shutil.rmtree(bundle_dir)
    os.makedirs(bundle_dir)

    shutil.copytree(model.model_path, os.path.join(bundle_dir, "model"))
    for fname, content in files.items():
        with open(os.path.join(bundle_dir, fname), "w") as f:
            f.write(content)

    zip_base = os.path.join(export_dir, f"{model_id}_docker_export")
    shutil.make_archive(zip_base, "zip", bundle_dir)

    return FileResponse(
        f"{zip_base}.zip",
        media_type="application/zip",
        filename=f"{safe_name}_docker_export.zip",
    )


@router.get("/models/{model_id}/export/onnx")
def export_onnx(model_id: UUID):
    """Best-effort ONNX export. The worker compiles + writes .onnx files into a
    shared-volume dir (raising a clear error if the model type is unsupported);
    the API zips them."""
    session = SyncSession()
    try:
        model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not model or not model.model_path or not os.path.isdir(model.model_path):
            raise HTTPException(status_code=404, detail="Model not found")

        library = library_for_project_sync(model.project_id, session)
        export_dir = os.path.join(settings.model_dir, "_exports")
        out_dir = os.path.join(export_dir, f"{model_id}_onnx")
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        run_op(library, "export_onnx", {
            "model_path": model.model_path,
            "model_name": model.model_name,
            "out_dir": out_dir,
        })

        safe_name = model.model_name.replace("/", "_")
        zip_base = os.path.join(export_dir, f"{model_id}_onnx_export")
        shutil.make_archive(zip_base, "zip", out_dir)
        return FileResponse(
            f"{zip_base}.zip",
            media_type="application/zip",
            filename=f"{safe_name}_onnx_export.zip",
        )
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

    # The frontend gates per-row actions (SHAP/cohort/compare/forecast/ONNX) on
    # what this project's library + this model's type actually support.
    library = await library_for_project(project_id, db)
    meta = library_meta(library) or {}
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
            "library": library,
            "supports_shap": bool(meta.get("supports_shap")),
            "supports_onnx": bool(meta.get("supports_onnx")),
        })
    return result_list


def _model_and_dataset(session, model_id):
    model = session.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not model or not model.model_path:
        raise HTTPException(status_code=404, detail="Model not found")
    dataset = session.query(Dataset).filter(Dataset.id == model.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return model, dataset


@router.get("/leaderboard/{project_id}/feature-importance/{model_id}")
def get_feature_importance(project_id: UUID, model_id: UUID):
    session = SyncSession()
    try:
        model, dataset = _model_and_dataset(session, model_id)
        library = library_for_project_sync(model.project_id, session)
        return run_op(library, "feature_importance", {
            "model_path": model.model_path,
            "file_path": dataset.file_path,
            "target": dataset.target_column,
            "model_name": model.model_name,
        })
    finally:
        session.close()


@router.get("/leaderboard/{project_id}/visualizations/{model_id}")
def get_model_visualizations(project_id: UUID, model_id: UUID):
    session = SyncSession()
    try:
        model, dataset = _model_and_dataset(session, model_id)
        library = library_for_project_sync(model.project_id, session)
        return run_op(library, "visualizations", {
            "model_path": model.model_path,
            "file_path": dataset.file_path,
            "target": dataset.target_column,
            "model_name": model.model_name,
        })
    finally:
        session.close()


@router.get("/leaderboard/{project_id}/cohort-analysis/{model_id}")
def get_cohort_analysis(project_id: UUID, model_id: UUID):
    session = SyncSession()
    try:
        model, dataset = _model_and_dataset(session, model_id)
        if not dataset.target_column:
            raise HTTPException(status_code=400, detail="Dataset has no target column")
        library = library_for_project_sync(model.project_id, session)
        return run_op(library, "cohort_analysis", {
            "model_path": model.model_path,
            "file_path": dataset.file_path,
            "target": dataset.target_column,
            "model_name": model.model_name,
        })
    finally:
        session.close()


@router.get("/leaderboard/{project_id}/shap/{model_id}")
def get_shap_values(project_id: UUID, model_id: UUID):
    session = SyncSession()
    try:
        model, dataset = _model_and_dataset(session, model_id)
        library = library_for_project_sync(model.project_id, session)
        return run_op(library, "shap_values", {
            "model_path": model.model_path,
            "file_path": dataset.file_path,
            "target": dataset.target_column,
            "model_name": model.model_name,
        })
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
        m.model_status = "champion" if m.id in body.model_ids else "candidate"
    await db.commit()

    return {"message": f"{len(body.model_ids)} model(s) set as champion"}


@router.post("/compare")
def compare_models(body: CompareRequest):
    """A/B evaluation: score the challenger against the current champion (or
    best-ranked model, if none is set) on the same labeled dataset."""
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

        library = library_for_project_sync(challenger.project_id, session)
        result = run_op(library, "compare", {
            "champion_path": champion.model_path,
            "champion_name": champion.model_name,
            "challenger_path": challenger.model_path,
            "challenger_name": challenger.model_name,
            "file_path": dataset.file_path,
            "target": target,
            "champion_id": str(champion.id),
            "challenger_id": str(challenger.id),
        })
        result["dataset_used"] = dataset.filename
        return result
    finally:
        session.close()
