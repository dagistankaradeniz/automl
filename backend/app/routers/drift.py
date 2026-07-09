import asyncio
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import ModelRecord, DriftMetric, DriftReport, Dataset
from app.schemas.schemas import DriftMetricResponse
from app.services.file_service import load_full_data, save_upload
from app.services.drift_service import compute_drift_report

router = APIRouter(prefix="/api/drift", tags=["drift"])


def _compute(reference_path: str, production_path: str) -> dict:
    reference_df = load_full_data(reference_path)
    production_df = load_full_data(production_path)
    return compute_drift_report(reference_df, production_df)


@router.post("/run")
async def run_drift(
    model_id: UUID = Form(...),
    production_dataset_id: UUID | None = Form(None),
    file: UploadFile | None = File(None),
    db: AsyncSession = Depends(get_db),
):
    """Create a drift report comparing a model's training data (reference) to new
    production data — either an uploaded file or an existing dataset in the project.
    """
    model = (await db.execute(select(ModelRecord).where(ModelRecord.id == model_id))).scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    ref_dataset = (await db.execute(select(Dataset).where(Dataset.id == model.dataset_id))).scalar_one_or_none()
    if not ref_dataset:
        raise HTTPException(status_code=404, detail="Reference dataset (model training data) not found")

    # Resolve the production data source.
    has_file = file is not None and (file.filename or "").strip() != ""
    if has_file:
        try:
            _, production_path, _ = await save_upload(file)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        production_name = file.filename
        production_dataset_ref = None
    elif production_dataset_id:
        prod_dataset = (
            await db.execute(select(Dataset).where(Dataset.id == production_dataset_id))
        ).scalar_one_or_none()
        if not prod_dataset:
            raise HTTPException(status_code=404, detail="Production dataset not found")
        production_path = prod_dataset.file_path
        production_name = prod_dataset.filename
        production_dataset_ref = prod_dataset.id
    else:
        raise HTTPException(status_code=400, detail="Provide a production file or dataset to compare against")

    try:
        result = await asyncio.to_thread(_compute, ref_dataset.file_path, production_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Drift computation failed: {e}")

    report = DriftReport(
        project_id=model.project_id,
        model_id=model.id,
        reference_dataset_id=ref_dataset.id,
        reference_dataset_name=ref_dataset.filename,
        production_dataset_id=production_dataset_ref,
        production_dataset_name=production_name,
        total_features=result["total_features"],
        drifted_features=result["drifted_features"],
        drift_detected=result["drift_detected"],
        details={"features": result["features"], "numeric_drift": result["numeric_drift"]},
    )
    db.add(report)
    await db.commit()
    await db.refresh(report)

    return {
        "id": str(report.id),
        "drift_detected": report.drift_detected,
        "total_features": report.total_features,
        "drifted_features": report.drifted_features,
    }


@router.get("/history/{project_id}")
async def drift_history(project_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(DriftReport)
        .where(DriftReport.project_id == project_id)
        .order_by(DriftReport.created_at.desc())
        .limit(100)
    )
    reports = result.scalars().all()
    return [
        {
            "id": str(r.id),
            "created_at": r.created_at.isoformat(),
            "reference_dataset_id": str(r.reference_dataset_id) if r.reference_dataset_id else None,
            "reference_dataset_name": r.reference_dataset_name,
            "production_dataset_id": str(r.production_dataset_id) if r.production_dataset_id else None,
            "production_dataset_name": r.production_dataset_name,
            "drift_detected": r.drift_detected,
            "total_features": r.total_features,
            "drifted_features": r.drifted_features,
        }
        for r in reports
    ]


@router.get("/detail/{report_id}")
async def drift_detail(report_id: UUID, db: AsyncSession = Depends(get_db)):
    report = (await db.execute(select(DriftReport).where(DriftReport.id == report_id))).scalar_one_or_none()
    if not report:
        raise HTTPException(status_code=404, detail="Drift report not found")
    details = report.details or {}
    return {
        "id": str(report.id),
        "created_at": report.created_at.isoformat(),
        "reference_dataset_name": report.reference_dataset_name,
        "production_dataset_name": report.production_dataset_name,
        "total_features": report.total_features,
        "drifted_features": report.drifted_features,
        "drift_detected": report.drift_detected,
        "features": details.get("features", []),
        "numeric_drift": details.get("numeric_drift", []),
    }


# ---- Legacy per-model metric endpoints (retained for backward compatibility) ----

@router.get("/metrics/{model_id}", response_model=list[DriftMetricResponse])
async def get_drift_metrics(model_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(DriftMetric)
        .where(DriftMetric.model_id == model_id)
        .order_by(DriftMetric.created_at.desc())
        .limit(50)
    )
    return result.scalars().all()


@router.get("/report/{model_id}")
async def get_drift_report(model_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(DriftMetric)
        .where(DriftMetric.model_id == model_id)
        .order_by(DriftMetric.created_at.desc())
    )
    metrics = result.scalars().all()
    drift_detected = any(m.drift_detected for m in metrics)
    return {
        "model_id": str(model_id),
        "drift_detected": drift_detected,
        "metrics_count": len(metrics),
        "recent_metrics": [
            {
                "metric_name": m.metric_name,
                "metric_value": m.metric_value,
                "drift_detected": m.drift_detected,
                "created_at": m.created_at.isoformat(),
            }
            for m in metrics[:20]
        ],
    }
