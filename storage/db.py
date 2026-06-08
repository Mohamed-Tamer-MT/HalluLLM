from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from config.settings import Settings, get_settings


def make_engine(settings: Settings | None = None) -> AsyncEngine:
    resolved_settings = settings or get_settings()
    connect_args: dict[str, object] = {}
    engine_kwargs: dict[str, object] = {"pool_pre_ping": True}
    if not resolved_settings.database_url.startswith("sqlite"):
        engine_kwargs.update(
            {
                "pool_size": resolved_settings.database_pool_size,
                "max_overflow": resolved_settings.database_max_overflow,
            }
        )
    if resolved_settings.database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_async_engine(
        resolved_settings.database_url,
        connect_args=connect_args,
        **engine_kwargs,
    )


def make_session_factory(
    settings: Settings | None = None,
    engine: AsyncEngine | None = None,
) -> async_sessionmaker[AsyncSession]:
    resolved_engine = engine or make_engine(settings)
    return async_sessionmaker(resolved_engine, expire_on_commit=False)


@asynccontextmanager
async def session_scope(
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> AsyncIterator[AsyncSession]:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        yield session


async def get_session() -> AsyncIterator[AsyncSession]:
    session_factory = make_session_factory()
    async with session_factory() as session:
        yield session


__all__ = ["get_session", "make_engine", "make_session_factory", "session_scope"]
