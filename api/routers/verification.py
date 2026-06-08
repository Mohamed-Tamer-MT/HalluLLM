from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Path, Query, Request, Response, status
from starlette.responses import StreamingResponse

from api.exceptions import InvalidJobState, JobNotReady, ResourceNotFound
from api.middleware.auth import APIKeyPrincipal, get_current_principal
from api.schemas import (
    APIError,
    JobStatus,
    VerificationJob,
    VerificationJobPage,
    VerificationResult,
)
from api.schemas import VerificationRequest as VerificationRequestSchema
from config.logging import get_logger
from pipeline.celery_app import celery_app
from pipeline.orchestrator import submit_verification_job_async
from storage.repos.verification_jobs import (
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    cancel_pending_job,
    get_user_job,
    list_user_jobs,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/v1", tags=["verification"])

STATUS_TO_API = {
    STATUS_PENDING: JobStatus.QUEUED,
    STATUS_PROCESSING: JobStatus.RUNNING,
    STATUS_DONE: JobStatus.SUCCEEDED,
    STATUS_FAILED: JobStatus.FAILED,
    STATUS_ERROR: JobStatus.FAILED,
}


def api_status(storage_status: str) -> JobStatus:
    return STATUS_TO_API.get(storage_status, JobStatus.FAILED)


def eta_seconds(storage_status: str) -> int:
    if storage_status == STATUS_PENDING:
        return 30
    if storage_status == STATUS_PROCESSING:
        return 10
    return 0


def utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_job(record: Any) -> VerificationJob:
    return VerificationJob(
        job_id=UUID(str(record.job_id)),
        status=api_status(str(record.status)),
        created_at=utc_datetime(record.created_at),
        eta_seconds=eta_seconds(str(record.status)),
    )


def session_factory_from_request(request: Request) -> Any:
    return request.app.state.session_factory


@router.post(
    "/verify",
    response_model=VerificationJob,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Create verification job",
    description=(
        "Validates a verification request, persists a job, and enqueues asynchronous "
        "processing."
    ),
    responses={
        202: {"description": "Verification job accepted for asynchronous processing."},
        401: {"model": APIError, "description": "Missing or invalid API key."},
        413: {"model": APIError, "description": "Request body exceeds configured text limits."},
        422: {"model": APIError, "description": "Request body failed validation."},
        429: {"model": APIError, "description": "API key exceeded the rate limit."},
    },
)
async def verify(
    payload: VerificationRequestSchema,
    request: Request,
    principal: Annotated[APIKeyPrincipal, Depends(get_current_principal)],
) -> VerificationJob:
    submitted = await submit_verification_job_async(
        source_documents=payload.source_documents,
        llm_output=payload.llm_output,
        options=payload.options,
        api_key_hash=principal.key_hash,
        user_id=principal.user_id,
        trace_id=getattr(request.state, "request_id", None),
    )
    record = await get_user_job(
        str(submitted["job_id"]),
        principal.user_id,
        session_factory=session_factory_from_request(request),
    )
    if record is None:
        return VerificationJob(
            job_id=UUID(str(submitted["job_id"])),
            status=JobStatus.QUEUED,
            created_at=datetime.now(UTC),
            eta_seconds=30,
        )
    return to_job(record)


@router.get(
    "/jobs/{job_id}",
    response_model=VerificationJob,
    summary="Get verification job",
    description="Returns the current status of a verification job owned by the authenticated user.",
    responses={
        200: {"description": "Verification job status returned."},
        401: {"model": APIError, "description": "Missing or invalid API key."},
        404: {"model": APIError, "description": "Job was not found for this user."},
        429: {"model": APIError, "description": "API key exceeded the rate limit."},
    },
)
async def get_job(
    request: Request,
    principal: Annotated[APIKeyPrincipal, Depends(get_current_principal)],
    job_id: Annotated[UUID, Path(description="Verification job UUID.")],
) -> VerificationJob:
    record = await get_user_job(
        str(job_id),
        principal.user_id,
        session_factory_from_request(request),
    )
    if record is None:
        raise ResourceNotFound("Verification job was not found.")
    return to_job(record)


@router.get(
    "/jobs/{job_id}/result",
    response_model=VerificationResult,
    summary="Get verification result",
    description="Returns the final verification result once the job has completed successfully.",
    responses={
        200: {"description": "Completed verification result returned."},
        202: {"model": APIError, "description": "Job is still processing."},
        401: {"model": APIError, "description": "Missing or invalid API key."},
        404: {"model": APIError, "description": "Job was not found for this user."},
        409: {"model": APIError, "description": "Job failed and has no result."},
        429: {"model": APIError, "description": "API key exceeded the rate limit."},
    },
)
async def get_result(
    request: Request,
    principal: Annotated[APIKeyPrincipal, Depends(get_current_principal)],
    job_id: Annotated[UUID, Path(description="Verification job UUID.")],
) -> VerificationResult:
    record = await get_user_job(
        str(job_id),
        principal.user_id,
        session_factory_from_request(request),
    )
    if record is None:
        raise ResourceNotFound("Verification job was not found.")
    if record.result is None:
        if record.status in {STATUS_PENDING, STATUS_PROCESSING}:
            raise JobNotReady("Verification job is still processing.")
        raise InvalidJobState("Verification job failed and has no result.")
    return VerificationResult.model_validate(record.result)


@router.get(
    "/jobs/{job_id}/stream",
    summary="Stream verification job status",
    description=(
        "Streams server-sent status updates every two seconds until the job succeeds "
        "or fails."
    ),
    responses={
        200: {
            "description": "SSE stream of job status events.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
        401: {"model": APIError, "description": "Missing or invalid API key."},
        404: {"model": APIError, "description": "Job was not found for this user."},
        429: {"model": APIError, "description": "API key exceeded the rate limit."},
    },
)
async def stream_job(
    request: Request,
    principal: Annotated[APIKeyPrincipal, Depends(get_current_principal)],
    job_id: Annotated[UUID, Path(description="Verification job UUID.")],
) -> StreamingResponse:
    initial_record = await get_user_job(
        str(job_id),
        principal.user_id,
        session_factory_from_request(request),
    )
    if initial_record is None:
        raise ResourceNotFound("Verification job was not found.")

    async def event_stream() -> AsyncIterator[str]:
        interval = float(getattr(request.app.state, "sse_poll_interval", 2.0))
        while True:
            record = await get_user_job(
                str(job_id),
                principal.user_id,
                session_factory_from_request(request),
            )
            if record is None:
                payload = {"job_id": str(job_id), "status": JobStatus.FAILED}
                yield f"event: data\ndata: {json.dumps(payload)}\n\n"
                break
            job = to_job(record)
            payload = job.model_dump(mode="json")
            yield f"event: data\ndata: {json.dumps(payload)}\n\n"
            if job.status in {JobStatus.SUCCEEDED, JobStatus.FAILED}:
                break
            await asyncio.sleep(interval)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get(
    "/jobs",
    response_model=VerificationJobPage,
    summary="List verification jobs",
    description="Returns a cursor-paginated list of jobs owned by the authenticated user.",
    responses={
        200: {"description": "Paginated jobs returned."},
        401: {"model": APIError, "description": "Missing or invalid API key."},
        429: {"model": APIError, "description": "API key exceeded the rate limit."},
    },
)
async def list_jobs(
    request: Request,
    principal: Annotated[APIKeyPrincipal, Depends(get_current_principal)],
    limit: Annotated[int, Query(ge=1, le=100, description="Maximum jobs to return.")] = 20,
    cursor: Annotated[
        UUID | None,
        Query(description="Job UUID cursor from the previous page."),
    ] = None,
) -> VerificationJobPage:
    records = await list_user_jobs(
        principal.user_id,
        limit=limit + 1,
        cursor=str(cursor) if cursor else None,
        session_factory=session_factory_from_request(request),
    )
    page_records = records[:limit]
    next_cursor = (
        UUID(str(page_records[-1].job_id)) if len(records) > limit and page_records else None
    )
    return VerificationJobPage(
        items=[to_job(record) for record in page_records],
        next_cursor=next_cursor,
    )


@router.delete(
    "/jobs/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Cancel pending verification job",
    description=(
        "Cancels a pending job owned by the authenticated user and revokes its Celery "
        "task."
    ),
    responses={
        204: {"description": "Pending job was cancelled."},
        401: {"model": APIError, "description": "Missing or invalid API key."},
        404: {"model": APIError, "description": "Job was not found for this user."},
        409: {"model": APIError, "description": "Job is not pending and cannot be cancelled."},
        429: {"model": APIError, "description": "API key exceeded the rate limit."},
    },
)
async def delete_job(
    request: Request,
    principal: Annotated[APIKeyPrincipal, Depends(get_current_principal)],
    job_id: Annotated[UUID, Path(description="Verification job UUID.")],
) -> Response:
    record = await get_user_job(
        str(job_id),
        principal.user_id,
        session_factory_from_request(request),
    )
    if record is None:
        raise ResourceNotFound("Verification job was not found.")
    if record.status != STATUS_PENDING:
        raise InvalidJobState("Only pending jobs can be cancelled.")

    task_id = (
        record.request_payload.get("task_id")
        if isinstance(record.request_payload, dict)
        else None
    )
    if task_id:
        try:
            celery_app.control.revoke(str(task_id), terminate=False)
        except Exception as exc:
            logger.warning(
                "celery.revoke_failed",
                job_id=str(job_id),
                task_id=task_id,
                error=str(exc),
            )
    await cancel_pending_job(
        str(job_id),
        principal.user_id,
        session_factory_from_request(request),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["router"]
