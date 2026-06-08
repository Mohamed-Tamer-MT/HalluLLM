from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import httpx
import pytest

from api.main import create_app
from api.middleware.auth import APIKeyPrincipal, get_current_principal
from storage.repos.verification_jobs import STATUS_DONE, STATUS_PENDING, STATUS_PROCESSING

JOB_ID = UUID("123e4567-e89b-12d3-a456-426614174000")
SECOND_JOB_ID = UUID("123e4567-e89b-12d3-a456-426614174099")
USER_ID = "user-1"


@dataclass
class FakeRecord:
    job_id: str
    status: str = STATUS_PENDING
    created_at: datetime = field(default_factory=lambda: datetime(2026, 6, 8, 12, 0, tzinfo=UTC))
    request_payload: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    user_id: str = USER_ID


@pytest.fixture
def sample_request() -> dict[str, Any]:
    return {
        "source_documents": ["Apollo 11 landed on the Moon on July 20, 1969."],
        "llm_output": "Apollo 11 landed on the Moon in July 1969.",
        "options": {"max_claims": 5},
    }


@pytest.fixture
def sample_result() -> dict[str, Any]:
    return {
        "job_id": str(JOB_ID),
        "faithfulness_score": 0.95,
        "verdict": "FAITHFUL",
        "claims": [
            {
                "claim_text": "Apollo 11 landed on the Moon in July 1969.",
                "label": "ENTAILED",
                "confidence": 0.95,
                "evidence_span": None,
                "hallucinated_span": None,
            }
        ],
        "processing_ms": 12.5,
        "model_used": "roberta-large-mnli",
    }


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Any:
    application = create_app(enable_auth=False)
    application.state.session_factory = object()
    application.state.sse_poll_interval = 0.001
    application.dependency_overrides[get_current_principal] = lambda: APIKeyPrincipal(
        key_hash="hash",
        user_id=USER_ID,
    )
    return application


async def make_client(application: Any) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


async def test_healthz(app: Any) -> None:
    async for client in make_client(app):
        response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_readyz_checks_dependencies(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSession:
        async def __aenter__(self) -> FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def execute(self, _query: object) -> None:
            return None

    class FakeRedis:
        async def ping(self) -> bool:
            return True

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

    class FakeAsyncClient:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            return None

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def get(self, _url: str) -> FakeResponse:
            return FakeResponse()

    app.state.session_factory = lambda: FakeSession()
    app.state.redis = FakeRedis()
    app.state.settings = type("Settings", (), {"model_server_url": "http://model"})()
    monkeypatch.setattr("api.routers.health.httpx", SimpleNamespace(AsyncClient=FakeAsyncClient))

    async for client in make_client(app):
        response = await client.get("/readyz")

    assert response.status_code == 200
    assert response.json()["checks"] == {"db": "ok", "redis": "ok", "model_server": "ok"}


async def test_verify_accepts_job(
    app: Any,
    monkeypatch: pytest.MonkeyPatch,
    sample_request: dict[str, Any],
) -> None:
    store: dict[str, FakeRecord] = {}

    async def fake_submit_verification_job_async(**_kwargs: Any) -> dict[str, str]:
        store[str(JOB_ID)] = FakeRecord(job_id=str(JOB_ID), request_payload={"task_id": "task-1"})
        return {"job_id": str(JOB_ID), "status": "PENDING", "task_id": "task-1"}

    async def fake_get_user_job(
        job_id: str,
        user_id: str,
        *_args: object,
        **_kwargs: object,
    ) -> FakeRecord | None:
        record = store.get(job_id)
        return record if record and record.user_id == user_id else None

    monkeypatch.setattr(
        "api.routers.verification.submit_verification_job_async",
        fake_submit_verification_job_async,
    )
    monkeypatch.setattr("api.routers.verification.get_user_job", fake_get_user_job)

    async for client in make_client(app):
        response = await client.post("/v1/verify", json=sample_request)

    assert response.status_code == 202
    body = response.json()
    assert body["job_id"] == str(JOB_ID)
    assert body["status"] == "QUEUED"
    assert body["eta_seconds"] == 30


async def test_get_job_returns_status(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_get_user_job(*_args: object, **_kwargs: object) -> FakeRecord:
        return FakeRecord(job_id=str(JOB_ID), status=STATUS_PROCESSING)

    monkeypatch.setattr("api.routers.verification.get_user_job", fake_get_user_job)

    async for client in make_client(app):
        response = await client.get(f"/v1/jobs/{JOB_ID}")

    assert response.status_code == 200
    assert response.json()["status"] == "RUNNING"


async def test_get_missing_job_returns_404(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_get_user_job(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("api.routers.verification.get_user_job", fake_get_user_job)

    async for client in make_client(app):
        response = await client.get(f"/v1/jobs/{JOB_ID}")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


async def test_get_result_returns_done_result(
    app: Any,
    monkeypatch: pytest.MonkeyPatch,
    sample_result: dict[str, Any],
) -> None:
    async def fake_get_user_job(*_args: object, **_kwargs: object) -> FakeRecord:
        return FakeRecord(job_id=str(JOB_ID), status=STATUS_DONE, result=sample_result)

    monkeypatch.setattr("api.routers.verification.get_user_job", fake_get_user_job)

    async for client in make_client(app):
        response = await client.get(f"/v1/jobs/{JOB_ID}/result")

    assert response.status_code == 200
    assert response.json()["faithfulness_score"] == 0.95


async def test_get_result_returns_202_when_processing(
    app: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_get_user_job(*_args: object, **_kwargs: object) -> FakeRecord:
        return FakeRecord(job_id=str(JOB_ID), status=STATUS_PROCESSING, result=None)

    monkeypatch.setattr("api.routers.verification.get_user_job", fake_get_user_job)

    async for client in make_client(app):
        response = await client.get(f"/v1/jobs/{JOB_ID}/result")

    assert response.status_code == 202
    assert response.json()["error"]["code"] == "job_not_ready"


async def test_stream_job_until_done(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    async def fake_get_user_job(*_args: object, **_kwargs: object) -> FakeRecord:
        nonlocal calls
        calls += 1
        status = STATUS_DONE if calls >= 3 else STATUS_PROCESSING
        return FakeRecord(job_id=str(JOB_ID), status=status)

    monkeypatch.setattr("api.routers.verification.get_user_job", fake_get_user_job)

    async for client in make_client(app):
        response = await client.get(f"/v1/jobs/{JOB_ID}/stream")

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert '"status": "SUCCEEDED"' in response.text


async def test_list_jobs_uses_cursor_pagination(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_list_user_jobs(*_args: object, **_kwargs: object) -> list[FakeRecord]:
        return [
            FakeRecord(job_id=str(JOB_ID), status=STATUS_DONE),
            FakeRecord(job_id=str(SECOND_JOB_ID), status=STATUS_PENDING),
        ]

    monkeypatch.setattr("api.routers.verification.list_user_jobs", fake_list_user_jobs)

    async for client in make_client(app):
        response = await client.get("/v1/jobs?limit=1")

    assert response.status_code == 200
    body = response.json()
    assert len(body["items"]) == 1
    assert body["next_cursor"] == str(JOB_ID)


async def test_delete_pending_job_revokes_celery_task(
    app: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revoked: list[str] = []

    async def fake_get_user_job(*_args: object, **_kwargs: object) -> FakeRecord:
        return FakeRecord(
            job_id=str(JOB_ID),
            status=STATUS_PENDING,
            request_payload={"task_id": "task-1"},
        )

    async def fake_cancel_pending_job(*_args: object, **_kwargs: object) -> FakeRecord:
        return FakeRecord(job_id=str(JOB_ID), status=STATUS_PENDING)

    monkeypatch.setattr("api.routers.verification.get_user_job", fake_get_user_job)
    monkeypatch.setattr("api.routers.verification.cancel_pending_job", fake_cancel_pending_job)
    monkeypatch.setattr(
        "api.routers.verification.celery_app.control.revoke",
        lambda task_id, terminate=False: revoked.append(task_id),
    )

    async for client in make_client(app):
        response = await client.delete(f"/v1/jobs/{JOB_ID}")

    assert response.status_code == 204
    assert revoked == ["task-1"]


async def test_request_size_rejects_large_llm_output(
    app: Any,
    sample_request: dict[str, Any],
) -> None:
    sample_request["llm_output"] = "x" * (10 * 1024 + 1)

    async for client in make_client(app):
        response = await client.post("/v1/verify", json=sample_request)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_auth_middleware_requires_api_key() -> None:
    application = create_app(enable_auth=True)
    application.state.session_factory = object()
    application.state.redis = object()

    async for client in make_client(application):
        response = await client.get(f"/v1/jobs/{JOB_ID}")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "authentication_failed"
