import uuid, secrets
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import ApiKey, Project
from app.schemas.schemas import ApiKeyCreate, ApiKeyResponse, ApiKeyFull
from app.auth import hash_key as _hash_key

router = APIRouter(prefix="/api/api-keys", tags=["api-keys"])


@router.get("/{project_id}")
async def list_api_keys(project_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(ApiKey).where(ApiKey.project_id == project_id).order_by(ApiKey.created_at.desc())
    )
    keys = result.scalars().all()
    return [
        ApiKeyResponse(
            id=k.id,
            project_id=k.project_id,
            name=k.name,
            key_prefix=k.key_prefix,
            active=k.active,
            created_at=k.created_at,
        )
        for k in keys
    ]


@router.post("/{project_id}")
async def create_api_key(project_id: UUID, body: ApiKeyCreate, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Project).where(Project.id == project_id))
    if not result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Project not found")

    raw = f"aml_{secrets.token_hex(24)}"
    key_obj = ApiKey(
        project_id=project_id,
        name=body.name,
        key_hash=_hash_key(raw),
        key_prefix=raw[:10],
    )
    db.add(key_obj)
    await db.commit()
    await db.refresh(key_obj)
    return ApiKeyFull(
        id=key_obj.id,
        project_id=key_obj.project_id,
        name=key_obj.name,
        key_prefix=key_obj.key_prefix,
        active=key_obj.active,
        created_at=key_obj.created_at,
        raw_key=raw,
    )


@router.delete("/{key_id}")
async def delete_api_key(key_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(ApiKey).where(ApiKey.id == key_id))
    key = result.scalar_one_or_none()
    if not key:
        raise HTTPException(status_code=404, detail="API key not found")
    await db.delete(key)
    await db.commit()
    return {"message": "API key deleted"}


@router.post("/{key_id}/toggle")
async def toggle_api_key(key_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(ApiKey).where(ApiKey.id == key_id))
    key = result.scalar_one_or_none()
    if not key:
        raise HTTPException(status_code=404, detail="API key not found")
    key.active = not key.active
    await db.commit()
    return {"message": f"API key {'activated' if key.active else 'deactivated'}"}
