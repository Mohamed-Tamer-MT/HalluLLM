from __future__ import annotations

import asyncio
import time
from uuid import UUID

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from testcontainers.postgres import PostgresContainer
from testcontainers.redis import RedisContainer

from api.schemas import HallucinatedSpan, HallucinationSeverity, VerificationOptions
from core.schemas import AtomicClaim, NLILabel, NLIResult
from storage.models import Base
from storage.repos.verification_jobs import STATUS_DONE, get_job


def _postgres_async_url(container: PostgresContainer) -> str:
    url = container.get_connection_url()
    return url.replace("postgresql+psycopg2://", "postgresql+asyncpg://").replace(
        "postgresql://",
        "postgresql+asyncpg://",
    )


def _redis_url(container: RedisContainer) -> str:
    host = container.get_container_host_ip()
    port = container.get_exposed_port(6379)
    return f"redis://{host}:{port}/0"


async def _create_schema(database_url: str) -> None:
    engine = create_async_engine(database_url)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    await engine.dispose()


@pytest.mark.integration
def test_verification_job_reaches_done_and_persists_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with PostgresContainer("postgres:16-alpine") as postgres:
        with RedisContainer("redis:7-alpine") as redis:
            database_url = _postgres_async_url(postgres)
            redis_url = _redis_url(redis)
            monkeypatch.setenv("APP_NAME", "faithfulness-verifier-test")
            monkeypatch.setenv("ENVIRONMENT", "test")
            monkeypatch.setenv("LOG_LEVEL", "INFO")
            monkeypatch.setenv("API_HOST", "127.0.0.1")
            monkeypatch.setenv("API_PORT", "8000")
            monkeypatch.setenv("CORS_ALLOWED_ORIGINS", '["http://localhost:8000"]')
            monkeypatch.setenv("DATABASE_URL", database_url)
            monkeypatch.setenv("DATABASE_POOL_SIZE", "1")
            monkeypatch.setenv("DATABASE_MAX_OVERFLOW", "0")
            monkeypatch.setenv("REDIS_URL", redis_url)
            monkeypatch.setenv("CELERY_BROKER_URL", redis_url)
            monkeypatch.setenv("CELERY_RESULT_BACKEND", redis_url)
            monkeypatch.setenv("MODEL_NAME", "microsoft/deberta-v3-large-mnli")
            monkeypatch.setenv("MODEL_ID", "microsoft/deberta-v3-large-mnli")
            monkeypatch.setenv("MODEL_REVISION", "main")
            monkeypatch.setenv("MODEL_DEVICE", "cpu")
            monkeypatch.setenv("MODEL_MAX_LENGTH", "512")
            monkeypatch.setenv("MODEL_SERVER_URL", "http://localhost:9000")
            monkeypatch.setenv("MODEL_SERVER_HOST", "127.0.0.1")
            monkeypatch.setenv("MODEL_SERVER_PORT", "9000")
            monkeypatch.setenv("NLI_BATCH_SIZE", "4")
            monkeypatch.setenv("ENTAILMENT_THRESHOLD", "0.7")
            monkeypatch.setenv("CONTRADICTION_THRESHOLD", "0.6")
            monkeypatch.setenv("NEUTRAL_THRESHOLD", "0.5")
            monkeypatch.setenv("HALLUCINATION_THRESHOLD", "0.6")
            monkeypatch.setenv("CLAIM_MAX_SENTENCES", "3")
            monkeypatch.setenv("LOCALIZATION_WINDOW_TOKENS", "96")
            monkeypatch.setenv("JOB_TIMEOUT_SECONDS", "120")
            monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "30")

            from config.settings import get_settings

            get_settings.cache_clear()
            asyncio.run(_create_schema(database_url))

            import pipeline.tasks as tasks
            from pipeline.celery_app import celery_app
            from pipeline.orchestrator import submit_verification_job

            async def fake_extract(
                self: object,
                text: str,
                options: VerificationOptions,
            ) -> list[AtomicClaim]:
                del self, options
                return [
                    AtomicClaim(
                        claim_id=UUID("123e4567-e89b-12d3-a456-426614199001"),
                        text="Apollo 11 landed on the Moon on July 21, 1969.",
                        source_sentence=text,
                        position=0,
                    )
                ]

            async def fake_score(
                self: object,
                claims: list[AtomicClaim],
                source_docs: list[str],
                batch_size: int = 16,
            ) -> list[NLIResult]:
                del self, source_docs, batch_size
                return [
                    NLIResult(
                        claim_id=claims[0].claim_id,
                        entailment_prob=0.02,
                        neutral_prob=0.03,
                        contradiction_prob=0.95,
                        label=NLILabel.CONTRADICTED,
                        latency_ms=1.0,
                    )
                ]

            async def fake_localize(
                self: object,
                nli_results: list[NLIResult],
                claims: list[AtomicClaim],
                original_output: str,
            ) -> list[HallucinatedSpan]:
                del self, nli_results, claims
                return [
                    HallucinatedSpan(
                        char_start=39,
                        char_end=52,
                        text=original_output[39:52],
                        severity=HallucinationSeverity.HIGH,
                    )
                ]

            monkeypatch.setattr(tasks.ClaimExtractor, "extract", fake_extract)
            monkeypatch.setattr(tasks.NLIScorer, "score_claims", fake_score)
            monkeypatch.setattr(tasks.SpanLocalizer, "localize", fake_localize)
            celery_app.conf.task_always_eager = True
            celery_app.conf.task_eager_propagates = True

            submitted = submit_verification_job(
                source_documents=["Apollo 11 landed on the Moon on July 20, 1969."],
                llm_output="Apollo 11 landed on the Moon on July 21, 1969.",
                options=VerificationOptions(),
            )
            job_id = submitted["job_id"]

            deadline = time.monotonic() + 30
            record = None
            while time.monotonic() < deadline:
                record = asyncio.run(get_job(job_id))
                if record is not None and record.status == STATUS_DONE:
                    break
                time.sleep(0.25)

            assert record is not None
            assert record.status == STATUS_DONE
            assert record.result is not None
            assert record.result["job_id"] == job_id
            assert record.result["verdict"] == "HALLUCINATED"
            assert record.result["claims"][0]["hallucinated_span"] is not None
