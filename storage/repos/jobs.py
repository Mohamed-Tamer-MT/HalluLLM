from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from storage.models import VerificationJobORM


class JobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        api_key_id: UUID | str | None,
        status: str,
        options: dict,
        job_id: UUID | str | None = None,
    ) -> VerificationJobORM:
        record = VerificationJobORM(
            id=UUID(str(job_id)) if job_id is not None else uuid4(),
            api_key_id=UUID(str(api_key_id)) if api_key_id is not None else None,
            status=status,
            options=options,
        )
        self.session.add(record)
        await self.session.commit()
        await self.session.refresh(record)
        return record

    async def get(self, job_id: UUID | str) -> VerificationJobORM | None:
        result = await self.session.execute(
            select(VerificationJobORM)
            .options(
                selectinload(VerificationJobORM.result_record),
                selectinload(VerificationJobORM.claim_records),
            )
            .where(VerificationJobORM.id == UUID(str(job_id)))
        )
        return result.scalar_one_or_none()

    async def update_status(
        self,
        job_id: UUID | str,
        status: str,
        *,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
        processing_ms: float | None = None,
    ) -> VerificationJobORM | None:
        record = await self.get(job_id)
        if record is None:
            return None
        record.status = status
        record.updated_at = datetime.now(UTC)
        if started_at is not None:
            record.started_at = started_at
        if completed_at is not None:
            record.completed_at = completed_at
        if processing_ms is not None:
            record.processing_ms = processing_ms
        await self.session.commit()
        await self.session.refresh(record)
        return record

    async def list_by_key(
        self,
        api_key_id: UUID | str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[VerificationJobORM]:
        result = await self.session.execute(
            select(VerificationJobORM)
            .where(VerificationJobORM.api_key_id == UUID(str(api_key_id)))
            .order_by(desc(VerificationJobORM.created_at), desc(VerificationJobORM.id))
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())


__all__ = ["JobRepository"]
