from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import TrainingSchedule, Dataset, Project
from app.schemas.schemas import ScheduleCreate, ScheduleUpdate, ScheduleResponse
from app.tasks import _compute_next_run

router = APIRouter(prefix="/api/schedules", tags=["schedules"])


@router.get("/{project_id}")
async def list_schedules(project_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(TrainingSchedule)
        .where(TrainingSchedule.project_id == project_id)
        .order_by(TrainingSchedule.created_at.desc())
    )
    return result.scalars().all()


@router.post("/{project_id}")
async def create_schedule(project_id: UUID, body: ScheduleCreate, db: AsyncSession = Depends(get_db)):
    proj_result = await db.execute(select(Project).where(Project.id == project_id))
    if not proj_result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Project not found")

    ds_result = await db.execute(select(Dataset).where(Dataset.id == body.dataset_id))
    if not ds_result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Dataset not found")

    schedule = TrainingSchedule(
        project_id=project_id,
        dataset_id=body.dataset_id,
        cron_expression=body.cron_expression,
        target_column=body.target_column,
        problem_type=body.problem_type,
        time_limit=body.time_limit,
        presets=body.presets,
    )
    db.add(schedule)
    await db.commit()
    await db.refresh(schedule)
    return schedule


@router.put("/{schedule_id}")
async def update_schedule(schedule_id: UUID, body: ScheduleUpdate, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(TrainingSchedule).where(TrainingSchedule.id == schedule_id))
    schedule = result.scalar_one_or_none()
    if not schedule:
        raise HTTPException(status_code=404, detail="Schedule not found")

    ds_result = await db.execute(select(Dataset).where(Dataset.id == body.dataset_id))
    if not ds_result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Dataset not found")

    schedule.dataset_id = body.dataset_id
    schedule.cron_expression = body.cron_expression
    schedule.target_column = body.target_column
    schedule.problem_type = body.problem_type
    schedule.time_limit = body.time_limit
    schedule.presets = body.presets
    # Any edit can invalidate the previously-computed next_run_at (new cron,
    # or just a stale one from before this schedule was paused) — always
    # recompute from now rather than only when cron_expression changed.
    schedule.next_run_at = _compute_next_run(body.cron_expression, datetime.utcnow())

    await db.commit()
    await db.refresh(schedule)
    return schedule


@router.delete("/{schedule_id}")
async def delete_schedule(schedule_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(TrainingSchedule).where(TrainingSchedule.id == schedule_id))
    schedule = result.scalar_one_or_none()
    if not schedule:
        raise HTTPException(status_code=404, detail="Schedule not found")
    await db.delete(schedule)
    await db.commit()
    return {"message": "Schedule deleted"}


@router.post("/{schedule_id}/toggle")
async def toggle_schedule(schedule_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(TrainingSchedule).where(TrainingSchedule.id == schedule_id))
    schedule = result.scalar_one_or_none()
    if not schedule:
        raise HTTPException(status_code=404, detail="Schedule not found")
    schedule.active = not schedule.active
    await db.commit()
    return {"message": f"Schedule {'activated' if schedule.active else 'deactivated'}"}
