"""
Async SQLAlchemy database engine, session factory, and lifecycle helpers.
"""

from collections.abc import AsyncGenerator
from pathlib import Path

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from bodyup_cloud.config.settings import settings

engine = create_async_engine(
    settings.database_url,
    echo=False,
    future=True,
)

async_session_maker = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


async def init_db() -> None:
    """Create all tables that don't yet exist."""
    filename = engine.url.database
    if engine.url.get_backend_name() == "sqlite" and filename:
        # Plain relative SQLite filenames resolve against the process directory.
        # SQLite handles its own file: URI modes, including shared in-memory DBs.
        if filename != ":memory:" and not filename.startswith("file:"):
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields an async session and ensures cleanup."""
    async with async_session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
