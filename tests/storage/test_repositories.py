from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from uuid import UUID

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from storage.models import Base, ClaimORM
from storage.repos import ApiKeyRepository, JobRepository, ResultRepository
from storage.repos.verification_jobs import STATUS_DONE, STATUS_PENDING, STATUS_PROCESSING


@pytest.fixture
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest.fixture
async def session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    async with session_factory() as resolved_session:
        yield resolved_session


async def test_api_key_repository_create_get_and_update_last_used(
    session: AsyncSession,
) -> None:
    repo = ApiKeyRepository(session)

    created = await repo.create(
        key_hash="hash-1",
        owner_email="owner@example.com",
        name="test key",
    )
    fetched = await repo.get_by_hash("hash-1")
    used_at = datetime(2026, 6, 8, 12, 0, tzinfo=UTC)
    updated = await repo.update_last_used("hash-1", used_at=used_at)

    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.owner_email == "owner@example.com"
    assert fetched.user_id == "owner@example.com"
    assert updated is not None
    assert updated.last_used_at is not None
    assert updated.last_used_at.replace(tzinfo=UTC) == used_at


async def test_job_repository_create_get_update_and_list_by_key(
    session: AsyncSession,
) -> None:
    api_key = await ApiKeyRepository(session).create(
        key_hash="hash-2",
        owner_email="owner@example.com",
    )
    jobs = JobRepository(session)
    first_job_id = UUID("123e4567-e89b-12d3-a456-426614174000")
    second_job_id = UUID("123e4567-e89b-12d3-a456-426614174001")

    first = await jobs.create(
        api_key_id=api_key.id,
        status=STATUS_PENDING,
        options={"max_claims": 3},
        job_id=first_job_id,
    )
    await jobs.create(
        api_key_id=api_key.id,
        status=STATUS_PENDING,
        options={"max_claims": 5},
        job_id=second_job_id,
    )
    fetched = await jobs.get(first.id)
    updated = await jobs.update_status(
        first.id,
        STATUS_PROCESSING,
        started_at=datetime(2026, 6, 8, 12, 1, tzinfo=UTC),
    )
    page = await jobs.list_by_key(api_key.id, limit=1, offset=0)

    assert fetched is not None
    assert fetched.options == {"max_claims": 3}
    assert updated is not None
    assert updated.status == STATUS_PROCESSING
    assert updated.started_at is not None
    assert len(page) == 1
    assert page[0].api_key_id == api_key.id


async def test_result_repository_saves_result_and_claim_rows(
    session: AsyncSession,
) -> None:
    api_key = await ApiKeyRepository(session).create(
        key_hash="hash-3",
        owner_email="owner@example.com",
    )
    job = await JobRepository(session).create(
        api_key_id=api_key.id,
        status=STATUS_DONE,
        options={},
    )
    claims = [
        {
            "claim_text": "Apollo 11 landed in July 1969.",
            "label": "ENTAILED",
            "confidence": 0.98,
            "evidence_span": {"text": "July 20, 1969"},
            "hallucinated_span": None,
        }
    ]

    result = await ResultRepository(session).save(
        job_id=job.id,
        faithfulness_score=0.98,
        verdict="FAITHFUL",
        claims=claims,
        model_used="model-a",
    )
    fetched = await ResultRepository(session).get_by_job_id(job.id)
    claim_rows = (await session.execute(select(ClaimORM))).scalars().all()

    assert fetched is not None
    assert fetched.job_id == result.job_id
    assert fetched.claims == claims
    assert len(claim_rows) == 1
    assert claim_rows[0].job_id == job.id
    assert claim_rows[0].text == "Apollo 11 landed in July 1969."
