from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from storage.db import make_session_factory
from storage.models.api_key import ApiKeyORM, APIKeyRecord


class ApiKeyRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        key_hash: str,
        owner_email: str,
        name: str | None = None,
        is_active: bool = True,
        api_key_id: UUID | str | None = None,
    ) -> ApiKeyORM:
        record = ApiKeyORM(
            id=UUID(str(api_key_id)) if api_key_id is not None else uuid4(),
            key_hash=key_hash,
            name=name,
            owner_email=owner_email,
            is_active=is_active,
        )
        self.session.add(record)
        await self.session.commit()
        await self.session.refresh(record)
        return record

    async def get_by_hash(self, key_hash: str) -> ApiKeyORM | None:
        result = await self.session.execute(
            select(ApiKeyORM).where(ApiKeyORM.key_hash == key_hash)
        )
        return result.scalar_one_or_none()

    async def update_last_used(
        self,
        key_hash: str,
        used_at: datetime | None = None,
    ) -> ApiKeyORM | None:
        record = await self.get_by_hash(key_hash)
        if record is None:
            return None
        record.last_used_at = used_at or datetime.now(UTC)
        await self.session.commit()
        await self.session.refresh(record)
        return record


async def get_active_api_key(
    key_hash: str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> APIKeyRecord | None:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(ApiKeyORM).where(
                APIKeyRecord.key_hash == key_hash,
                APIKeyRecord.is_active.is_(True),
            )
        )
        record = result.scalar_one_or_none()
        if record is not None:
            record.last_used_at = datetime.now(UTC)
            await session.commit()
        return record


__all__ = ["ApiKeyRepository", "get_active_api_key"]
