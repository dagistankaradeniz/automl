"""API-side helpers to run a backend method on the right per-library worker.

The lean API image has no ML library installed, so every model-touching
operation is executed as a Celery task on the project's library queue and its
result awaited. `run_op` is blocking (it calls AsyncResult.get); call it
directly from sync route handlers, or via starlette.run_in_threadpool from
async ones so the event loop isn't blocked.
"""
from __future__ import annotations

from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from celery.exceptions import TimeoutError as CeleryTimeoutError

from app.services.automl.registry import LIBRARY_QUEUES


# Per-operation wait budgets (seconds). SHAP/feature-importance are heavy.
TIMEOUTS = {
    "predict": 60,
    "predict_source": 120,
    "get_problem_type": 30,
    "feature_importance": 240,
    "visualizations": 180,
    "shap_values": 300,
    "cohort_analysis": 180,
    "compare": 180,
    "export_onnx": 240,
    "serving_export_files": 60,  # H2O fetches a MOJO from the live cluster lazily here
    "forecast": 120,
}
DEFAULT_TIMEOUT = 120


def run_op(library: str, method: str, payload: dict, timeout: int | None = None):
    """Dispatch `backend.<method>(**payload)` to the library's worker and block
    on the result, translating failures into HTTP errors."""
    from app.tasks import automl_dispatch_task  # deferred: avoids import cycle

    queue = LIBRARY_QUEUES.get(library, library)
    wait = timeout if timeout is not None else TIMEOUTS.get(method, DEFAULT_TIMEOUT)
    async_result = automl_dispatch_task.apply_async(args=[library, method, payload], queue=queue)
    try:
        return async_result.get(timeout=wait)
    except CeleryTimeoutError:
        raise HTTPException(status_code=504, detail=f"'{method}' timed out after {wait}s")
    except HTTPException:
        raise
    except (ValueError, NotImplementedError) as e:
        # Adapters raise ValueError for client-fixable problems (e.g. ONNX
        # unsupported for this model type) and NotImplementedError for
        # capability gaps (e.g. a library with no ONNX/SHAP support at all) —
        # both are client-facing 400s, not server errors.
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def library_for_project(project_id: UUID, db: AsyncSession) -> str:
    from app.models.db_models import Project
    row = (
        await db.execute(select(Project.automl_library).where(Project.id == project_id))
    ).scalar_one_or_none()
    return row or "autogluon"


def library_for_project_sync(project_id, session) -> str:
    from app.models.db_models import Project
    project = session.query(Project).filter(Project.id == project_id).first()
    return (project.automl_library if project else None) or "autogluon"
