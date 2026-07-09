from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

engine = create_async_engine(settings.database_url, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

sync_database_url = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
sync_engine = create_engine(sync_database_url, pool_pre_ping=True)
SyncSession = sessionmaker(bind=sync_engine, class_=Session)


class Base(DeclarativeBase):
    pass


async def get_db():
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


def run_migrations() -> None:
    """Bring the database schema up to date via Alembic.

    Runs synchronously (Alembic is not async-aware); call it from a thread when
    inside an event loop. This replaces the old ``create_all`` bootstrap so the
    schema is versioned and future changes are migratable.
    """
    from pathlib import Path
    from alembic import command
    from alembic.config import Config

    backend_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    command.upgrade(cfg, "head")


async def init_db():
    import asyncio
    await asyncio.to_thread(run_migrations)
