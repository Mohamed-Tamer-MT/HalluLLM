from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Select, desc, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from storage.db import make_session_factory
from storage.models.verification import VerificationJobRecord

STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_DONE = "DONE"
STATUS_FAILED = "FAILED"
STATUS_ERROR = "ERROR"


def _job_options() -> tuple:
    return (
        selectinload(VerificationJobRecord.result_record),
        selectinload(VerificationJobRecord.claim_records),
    )


async def create_or_update_job(
    job_id: str,
    request_payload: dict[str, Any],
    status: str = STATUS_PENDING,
    api_key_hash: str | None = None,
    user_id: str | None = None,
    preserve_existing_status: bool = False,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> VerificationJobRecord:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        record = await session.get(VerificationJobRecord, job_id)
        if record is None:
            record = VerificationJobRecord(
                job_id=job_id,
                status=status,
                created_at=datetime.now(UTC),
                request_payload=request_payload,
                api_key_hash=api_key_hash,
                user_id=user_id,
            )
            session.add(record)
        else:
            record.request_payload = request_payload
            if not preserve_existing_status:
                record.status = status
            record.error_message = None
            if api_key_hash is not None:
                record.api_key_hash = api_key_hash
            if user_id is not None:
                record.user_id = user_id
        await session.commit()
        return record


async def mark_processing(
    job_id: str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    await update_job_status(
        job_id,
        STATUS_PROCESSING,
        started_at=datetime.now(UTC),
        error_message=None,
        session_factory=session_factory,
    )


async def mark_failed(
    job_id: str,
    error_message: str,
    status: str = STATUS_FAILED,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    await update_job_status(
        job_id,
        status,
        error_message=error_message,
        completed_at=datetime.now(UTC) if status == STATUS_ERROR else None,
        session_factory=session_factory,
    )


async def persist_result(
    job_id: str,
    result: dict[str, Any],
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        result_row = await session.execute(
            select(VerificationJobRecord)
            .options(*_job_options())
            .where(VerificationJobRecord.id == job_id)
        )
        record = result_row.scalar_one_or_none()
        if record is None:
            record = VerificationJobRecord(
                job_id=job_id,
                status=STATUS_DONE,
                created_at=datetime.now(UTC),
                completed_at=datetime.now(UTC),
                request_payload={},
                result=result,
            )
            session.add(record)
        else:
            record.status = STATUS_DONE
            record.completed_at = datetime.now(UTC)
            record.error_message = None
            record.result = result
        await session.commit()


async def update_job_status(
    job_id: str,
    status: str,
    started_at: datetime | None = None,
    completed_at: datetime | None = None,
    error_message: str | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        record = await session.get(VerificationJobRecord, job_id)
        if record is None:
            record = VerificationJobRecord(
                job_id=job_id,
                status=status,
                created_at=datetime.now(UTC),
                request_payload={},
            )
            session.add(record)
        else:
            record.status = status
        if started_at is not None:
            record.started_at = started_at
        if completed_at is not None:
            record.completed_at = completed_at
        record.error_message = error_message
        await session.commit()


async def get_job(
    job_id: str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> VerificationJobRecord | None:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(VerificationJobRecord)
            .options(*_job_options())
            .where(VerificationJobRecord.id == job_id)
        )
        return result.scalar_one_or_none()


async def get_user_job(
    job_id: str,
    user_id: str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> VerificationJobRecord | None:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(VerificationJobRecord).options(*_job_options()).where(
                VerificationJobRecord.job_id == job_id,
                VerificationJobRecord.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()


async def list_user_jobs(
    user_id: str,
    limit: int,
    cursor: str | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> list[VerificationJobRecord]:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        statement: Select[tuple[VerificationJobRecord]] = (
            select(VerificationJobRecord)
            .options(*_job_options())
            .where(VerificationJobRecord.user_id == user_id)
            .order_by(desc(VerificationJobRecord.created_at), desc(VerificationJobRecord.job_id))
            .limit(limit)
        )
        if cursor is not None:
            cursor_record = await session.get(VerificationJobRecord, cursor)
            if cursor_record is not None:
                statement = statement.where(
                    (VerificationJobRecord.created_at < cursor_record.created_at)
                    | (
                        (VerificationJobRecord.created_at == cursor_record.created_at)
                        & (VerificationJobRecord.job_id < cursor_record.job_id)
                    )
                )
        result = await session.execute(statement)
        return list(result.scalars().all())


async def cancel_pending_job(
    job_id: str,
    user_id: str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> VerificationJobRecord | None:
    factory = session_factory or make_session_factory()
    async with factory() as session:
        record = await session.get(VerificationJobRecord, job_id)
        if record is None or record.user_id != user_id or record.status != STATUS_PENDING:
            return record if record is not None and record.user_id == user_id else None
        await session.execute(
            update(VerificationJobRecord)
            .where(VerificationJobRecord.job_id == job_id)
            .values(status=STATUS_FAILED, completed_at=datetime.now(UTC), error_message="cancelled")
        )
        await session.commit()
        return record


async def purge_old_jobs(
    days: int,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> int:
    cutoff = datetime.now(UTC) - timedelta(days=days)
    factory = session_factory or make_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(VerificationJobRecord).where(VerificationJobRecord.created_at < cutoff)
        )
        records = list(result.scalars().all())
        for record in records:
            await session.delete(record)
        await session.commit()
        return len(records)


__all__ = [
    "STATUS_DONE",
    "STATUS_ERROR",
    "STATUS_FAILED",
    "STATUS_PENDING",
    "STATUS_PROCESSING",
    "create_or_update_job",
    "cancel_pending_job",
    "get_job",
    "get_user_job",
    "list_user_jobs",
    "mark_failed",
    "mark_processing",
    "persist_result",
    "purge_old_jobs",
    "update_job_status",
]
