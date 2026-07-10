from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select, or_, delete
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.database import get_db
from app.models.db_models import Project, Dataset, ModelRecord
from app.schemas.schemas import ProjectCreate, ProjectUpdate, ProjectResponse
from app.services.file_service import delete_dataset_artifacts
from app.services.automl.registry import list_libraries, library_meta

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _has_active_training(project) -> bool:
    return any(
        ds.status == "processing"
        or any(m.status in ("pending", "running") for m in ds.models)
        for ds in project.datasets
    )


@router.get("/automl-libraries")
async def get_automl_libraries():
    """Catalog for the project-creation library picker (each entry annotated
    with `available` — unavailable ones are shown but can't be selected yet)."""
    return list_libraries()


@router.post("", response_model=ProjectResponse)
async def create_project(body: ProjectCreate, db: AsyncSession = Depends(get_db)):
    meta = library_meta(body.automl_library) or {}
    project = Project(
        name=body.name,
        description=body.description,
        automl_library=body.automl_library,
        automl_library_version=meta.get("version"),
    )
    db.add(project)
    await db.commit()
    await db.refresh(project)
    return project


@router.get("", response_model=list[ProjectResponse])
async def list_projects(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Project)
        .options(joinedload(Project.datasets).joinedload(Dataset.models))
        .order_by(Project.created_at.desc())
    )
    projects = result.unique().scalars().all()
    for p in projects:
        p.training_in_progress = _has_active_training(p)
    return projects


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(project_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Project)
        .options(joinedload(Project.datasets).joinedload(Dataset.models))
        .where(Project.id == project_id)
    )
    project = result.unique().scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    project.training_in_progress = _has_active_training(project)
    return project


@router.put("/{project_id}", response_model=ProjectResponse)
async def update_project(project_id: UUID, body: ProjectUpdate, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Project).where(Project.id == project_id))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    project.name = body.name
    project.description = body.description
    await db.commit()
    await db.refresh(project)
    return project


@router.delete("/{project_id}")
async def delete_project(project_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Project).where(Project.id == project_id))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Capture the project's datasets so we can reclaim their on-disk artifacts
    # (model files + uploaded sources) after the rows are gone.
    ds_rows = await db.execute(
        select(Dataset.id, Dataset.file_path).where(Dataset.project_id == project_id)
    )
    datasets_info = ds_rows.all()

    # Issue a Core DELETE and let the database cascade to datasets, models,
    # predictions, votes, api_keys, schedules, and drift rows (FKs are
    # ON DELETE CASCADE). Avoids ORM relationship lazy-loads under asyncio.
    await db.execute(delete(Project).where(Project.id == project_id))
    await db.commit()

    for ds_id, file_path in datasets_info:
        delete_dataset_artifacts(ds_id, file_path)

    return {"ok": True}
