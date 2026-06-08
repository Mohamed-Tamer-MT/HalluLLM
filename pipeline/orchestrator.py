from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import UUID, uuid4

from celery import chain, chord
from celery.canvas import Signature

from api.schemas import VerificationOptions, VerificationResult
from pipeline.tasks import (
    INPUT_KEY,
    extract_claims_task,
    finalize_verification_task,
    localize_spans_task,
    mark_verification_failed_task,
    run_verification_job,
    score_claims_task,
)
from storage.redis_client import make_redis_client
from storage.repos.verification_jobs import create_or_update_job, get_job


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def build_verification_canvas(job_id: str) -> Signature:
    workflow = chain(
        extract_claims_task.si(job_id, "", {}),
        score_claims_task.si(job_id, [], []),
        chord(
            [localize_spans_task.si(job_id, [], [])],
            finalize_verification_task.s(job_id),
        ),
    )
    workflow.link_error(mark_verification_failed_task.s(job_id))
    return workflow


def submit_verification_job(
    source_documents: list[str],
    llm_output: str,
    options: VerificationOptions | dict | None = None,
    job_id: str | UUID | None = None,
    api_key_hash: str | None = None,
    user_id: str | None = None,
    trace_id: str | None = None,
) -> dict[str, str]:
    resolved_job_id = str(job_id or uuid4())
    resolved_options = (
        options
        if isinstance(options, VerificationOptions)
        else VerificationOptions.model_validate(options or {})
    )
    payload = {
        "source_documents": source_documents,
        "llm_output": llm_output,
        "options": resolved_options.model_dump(mode="json"),
        "trace_id": trace_id,
    }
    _run(_seed_job(resolved_job_id, payload, api_key_hash=api_key_hash, user_id=user_id))
    async_result = run_verification_job.apply_async(args=[resolved_job_id])
    task_id = str(async_result.id or "")
    payload["task_id"] = task_id
    _run(
        create_or_update_job(
            resolved_job_id,
            payload,
            api_key_hash=api_key_hash,
            user_id=user_id,
            preserve_existing_status=True,
        )
    )
    return {
        "job_id": resolved_job_id,
        "status": "PENDING",
        "task_id": task_id,
    }


async def submit_verification_job_async(
    source_documents: list[str],
    llm_output: str,
    options: VerificationOptions | dict | None = None,
    job_id: str | UUID | None = None,
    api_key_hash: str | None = None,
    user_id: str | None = None,
    trace_id: str | None = None,
) -> dict[str, str]:
    resolved_job_id = str(job_id or uuid4())
    resolved_options = (
        options
        if isinstance(options, VerificationOptions)
        else VerificationOptions.model_validate(options or {})
    )
    payload = {
        "source_documents": source_documents,
        "llm_output": llm_output,
        "options": resolved_options.model_dump(mode="json"),
        "trace_id": trace_id,
    }
    await _seed_job(resolved_job_id, payload, api_key_hash=api_key_hash, user_id=user_id)
    async_result = run_verification_job.apply_async(args=[resolved_job_id])
    task_id = str(async_result.id or "")
    payload["task_id"] = task_id
    await create_or_update_job(
        resolved_job_id,
        payload,
        api_key_hash=api_key_hash,
        user_id=user_id,
        preserve_existing_status=True,
    )
    return {
        "job_id": resolved_job_id,
        "status": "PENDING",
        "task_id": task_id,
    }


async def get_verification_result(job_id: str | UUID) -> VerificationResult | None:
    record = await get_job(str(job_id))
    if record is None or record.result is None:
        return None
    return VerificationResult.model_validate(record.result)


async def _seed_job(
    job_id: str,
    payload: dict[str, Any],
    api_key_hash: str | None = None,
    user_id: str | None = None,
) -> None:
    redis = make_redis_client()
    try:
        await redis.set(INPUT_KEY.format(job_id=job_id), json.dumps(payload))
    finally:
        await redis.aclose()
    await create_or_update_job(job_id, payload, api_key_hash=api_key_hash, user_id=user_id)


__all__ = [
    "build_verification_canvas",
    "get_verification_result",
    "submit_verification_job",
    "submit_verification_job_async",
]
