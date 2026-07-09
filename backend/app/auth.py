import hashlib
from datetime import datetime

from fastapi import Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import ApiKey


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


async def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: AsyncSession = Depends(get_db),
) -> ApiKey:
    """Authenticate an external caller by ``X-API-Key`` header.

    Returns the matching active :class:`ApiKey` and stamps ``last_used_at`` so
    key usage is auditable. Raises 401 when the header is missing, unknown, or
    disabled.
    """
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")

    result = await db.execute(
        select(ApiKey).where(
            ApiKey.key_hash == hash_key(x_api_key),
            ApiKey.active.is_(True),
        )
    )
    key = result.scalar_one_or_none()
    if not key:
        raise HTTPException(status_code=401, detail="Invalid or inactive API key")

    key.last_used_at = datetime.utcnow()
    await db.commit()
    return key
