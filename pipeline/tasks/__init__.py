from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from celery import Task

from api.schemas import (
    ClaimLabel,
    ClaimResult,
    VerificationOptions,
    VerificationResult,
    VerificationVerdict,
)
from config.logging import bind_contextvars, clear_contextvars, get_logger
from config.settings import get_settings
from core.claim_extractor import ClaimExtractor
from core.nli_scorer import NLIScorer
from core.schemas import AtomicClaim, NLILabel, NLIResult
from core.span_localizer import SpanLocalizer
from monitoring.metrics import (
    FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL,
    FAITHFULNESS_VERIFIER_CLAIM_COUNT,
    FAITHFULNESS_VERIFIER_JOBS_TOTAL,
)
from pipeline.celery_app import celery_app
from storage.redis_client import make_redis_client
from storage.repos.verification_jobs import (
    STATUS_ERROR,
    mark_failed,
    mark_processing,
    purge_old_jobs,
    persist_result,
)

logger = get_logger(__name__)
VERIFICATION_JOBS_TOTAL = FAITHFULNESS_VERIFIER_JOBS_TOTAL

INPUT_KEY = "verification:{job_id}:input"
CLAIMS_KEY = "verification:{job_id}:claims"
NLI_RESULTS_KEY = "verification:{job_id}:nli_results"
SPANS_KEY = "verification:{job_id}:spans"
RESULT_KEY = "verification:{job_id}:result"


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


async def _redis_get_json(job_id: str, template: str) -> Any | None:
    redis = make_redis_client()
    try:
        raw_value = await redis.get(template.format(job_id=job_id))
        return json.loads(raw_value) if raw_value else None
    finally:
        await redis.aclose()


async def _redis_set_json(job_id: str, template: str, value: Any) -> None:
    redis = make_redis_client()
    try:
        await redis.set(template.format(job_id=job_id), json.dumps(value))
    finally:
        await redis.aclose()


async def _load_input(job_id: str) -> dict[str, Any]:
    payload = await _redis_get_json(job_id, INPUT_KEY)
    if not isinstance(payload, dict):
        raise ValueError(f"missing verification input for job {job_id}")
    return payload


def _model_id_from_payload(payload: dict[str, Any] | None = None) -> str:
    options = payload.get("options") if payload else None
    if isinstance(options, dict) and options.get("model_id"):
        return str(options["model_id"])
    return get_settings().model_id


def _bind_job_context(job_id: str, payload: dict[str, Any] | None = None) -> None:
    trace_id = payload.get("trace_id") if payload else None
    bind_contextvars(
        job_id=job_id,
        trace_id=str(trace_id) if trace_id else None,
        model_id=_model_id_from_payload(payload),
    )


async def _with_job_context(
    job_id: str,
    operation: str,
    handler: Callable[[dict[str, Any]], Awaitable[Any]],
) -> Any:
    started_at = time.perf_counter()
    payload = await _load_input(job_id)
    _bind_job_context(job_id, payload)
    try:
        result = await handler(payload)
        logger.info(
            operation,
            duration_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
        )
        return result
    finally:
        clear_contextvars()


@celery_app.task(
    bind=True,
    max_retries=3,
    acks_late=True,
    name="pipeline.tasks.run_verification_job",
)
def run_verification_job(self: Task, job_id: str) -> dict[str, str]:
    try:
        payload = _run(_load_input(job_id))
        _bind_job_context(job_id, payload)
        started_at = time.perf_counter()
        _run(mark_processing(job_id))
        from pipeline.orchestrator import build_verification_canvas

        async_result = build_verification_canvas(job_id).apply_async()
        logger.info(
            "verification_job.started",
            duration_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
        )
        return {
            "job_id": job_id,
            "status": "PROCESSING",
            "canvas_id": async_result.id,
        }
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        if self.request.retries >= self.max_retries:
            _run(mark_failed(job_id, str(exc), status=STATUS_ERROR))
            logger.critical("verification_job.retries_exhausted", error=str(exc))
            VERIFICATION_JOBS_TOTAL.labels(status="error", verdict="unknown").inc()
            return {"job_id": job_id, "status": STATUS_ERROR, "error": str(exc)}
        raise self.retry(exc=exc, countdown=2**self.request.retries) from exc
    finally:
        clear_contextvars()


@celery_app.task(name="pipeline.tasks.extract_claims_task")
def extract_claims_task(job_id: str, text: str, options: dict) -> list[dict]:
    async def _extract() -> list[dict]:
        await mark_processing(job_id)

        async def handler(payload: dict[str, Any]) -> list[dict]:
            resolved_text = str(payload.get("llm_output") or text)
            resolved_options = VerificationOptions.model_validate(
                payload.get("options") or options
            )
            claims = await ClaimExtractor().extract(resolved_text, resolved_options)
            serialized_claims = [claim.model_dump(mode="json") for claim in claims]
            await _redis_set_json(job_id, CLAIMS_KEY, serialized_claims)
            FAITHFULNESS_VERIFIER_CLAIM_COUNT.observe(len(serialized_claims))
            return serialized_claims

        return await _with_job_context(job_id, "verification_claims.extracted", handler)

    try:
        return _run(_extract())
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        logger.exception("verification_claims.failed", job_id=job_id, error=str(exc))
        raise


@celery_app.task(name="pipeline.tasks.score_claims_task")
def score_claims_task(
    job_id: str,
    claims: list[dict],
    source_docs: list[str],
) -> list[dict]:
    async def _score() -> list[dict]:
        await mark_processing(job_id)

        async def handler(payload: dict[str, Any]) -> list[dict]:
            cached_claims = await _redis_get_json(job_id, CLAIMS_KEY)
            if isinstance(cached_claims, list):
                FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL.labels(stage="claims").inc()
            resolved_claims = cached_claims if isinstance(cached_claims, list) else claims
            resolved_source_docs = payload.get("source_documents") or source_docs
            atomic_claims = [AtomicClaim.model_validate(claim) for claim in resolved_claims]
            nli_results = await NLIScorer().score_claims(
                atomic_claims,
                list(resolved_source_docs),
                batch_size=get_settings().nli_batch_size,
            )
            serialized_results = [result.model_dump(mode="json") for result in nli_results]
            await _redis_set_json(job_id, NLI_RESULTS_KEY, serialized_results)
            return serialized_results

        return await _with_job_context(job_id, "verification_nli.scored", handler)

    try:
        return _run(_score())
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        logger.exception("verification_nli.failed", job_id=job_id, error=str(exc))
        raise


@celery_app.task(name="pipeline.tasks.localize_spans_task")
def localize_spans_task(
    job_id: str,
    nli_results: list[dict],
    claims: list[dict],
) -> list[dict]:
    async def _localize() -> list[dict]:
        await mark_processing(job_id)

        async def handler(payload: dict[str, Any]) -> list[dict]:
            cached_results = await _redis_get_json(job_id, NLI_RESULTS_KEY)
            cached_claims = await _redis_get_json(job_id, CLAIMS_KEY)
            if isinstance(cached_results, list):
                FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL.labels(stage="nli_results").inc()
            if isinstance(cached_claims, list):
                FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL.labels(stage="claims").inc()
            resolved_results = (
                cached_results if isinstance(cached_results, list) else nli_results
            )
            resolved_claims = cached_claims if isinstance(cached_claims, list) else claims
            spans = await SpanLocalizer().localize(
                [NLIResult.model_validate(result) for result in resolved_results],
                [AtomicClaim.model_validate(claim) for claim in resolved_claims],
                str(payload.get("llm_output") or ""),
            )
            serialized_spans = [span.model_dump(mode="json") for span in spans]
            await _redis_set_json(job_id, SPANS_KEY, serialized_spans)
            return serialized_spans

        return await _with_job_context(job_id, "verification_spans.localized", handler)

    try:
        return _run(_localize())
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        logger.exception("verification_spans.failed", job_id=job_id, error=str(exc))
        raise


@celery_app.task(name="pipeline.tasks.finalize_verification_task")
def finalize_verification_task(_header_result: Any, job_id: str) -> dict:
    async def _finalize() -> dict:
        started_at = time.perf_counter()
        payload = await _load_input(job_id)
        _bind_job_context(job_id, payload)
        try:
            claims_payload = await _redis_get_json(job_id, CLAIMS_KEY) or []
            nli_payload = await _redis_get_json(job_id, NLI_RESULTS_KEY) or []
            spans_payload = await _redis_get_json(job_id, SPANS_KEY) or []
            if claims_payload:
                FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL.labels(stage="claims").inc()
            if nli_payload:
                FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL.labels(stage="nli_results").inc()
            if spans_payload:
                FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL.labels(stage="spans").inc()

            claims = [AtomicClaim.model_validate(claim) for claim in claims_payload]
            nli_results = [NLIResult.model_validate(result) for result in nli_payload]
            span_by_claim_id = _map_spans_to_claims(nli_results, spans_payload)
            claim_results = [
                _to_claim_result(claim, result, span_by_claim_id.get(str(claim.claim_id)))
                for claim, result in zip(claims, nli_results, strict=True)
            ]
            duration_ms = (time.perf_counter() - started_at) * 1000.0
            result = VerificationResult(
                job_id=UUID(job_id),
                faithfulness_score=_faithfulness_score(nli_results),
                verdict=_verdict(nli_results),
                claims=claim_results,
                processing_ms=duration_ms,
                model_used=_model_id_from_payload(payload),
            )
            serialized_result = result.model_dump(mode="json")
            await _redis_set_json(job_id, RESULT_KEY, serialized_result)
            await persist_result(job_id, serialized_result)
            VERIFICATION_JOBS_TOTAL.labels(
                status="success",
                verdict=result.verdict.value,
            ).inc()
            logger.info(
                "verification_job.completed",
                verdict=result.verdict.value,
                claim_count=len(claim_results),
                duration_ms=round(duration_ms, 2),
            )
            return serialized_result
        finally:
            clear_contextvars()

    try:
        return _run(_finalize())
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        VERIFICATION_JOBS_TOTAL.labels(status="failed", verdict="unknown").inc()
        logger.exception("verification_job.finalize_failed", job_id=job_id, error=str(exc))
        raise


@celery_app.task(name="pipeline.tasks.mark_verification_failed_task")
def mark_verification_failed_task(request: Any, exc: Any, traceback: Any, job_id: str) -> None:
    del request, traceback
    _run(mark_failed(job_id, str(exc)))
    VERIFICATION_JOBS_TOTAL.labels(status="failed", verdict="unknown").inc()
    logger.error("verification_job.failed", job_id=job_id, error=str(exc))


@celery_app.task(name="pipeline.tasks.purge_old_jobs_task")
def purge_old_jobs_task(days: int | None = None) -> dict[str, int]:
    started_at = time.perf_counter()
    retention_days = days or get_settings().job_retention_days
    deleted = _run(purge_old_jobs(retention_days))
    logger.info(
        "verification_jobs.purged",
        deleted=deleted,
        retention_days=retention_days,
        duration_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
    )
    return {"deleted": int(deleted)}


def _map_spans_to_claims(
    nli_results: list[NLIResult],
    spans_payload: list[dict],
) -> dict[str, dict]:
    neutral_threshold = get_settings().neutral_threshold
    unsupported_results = [
        result
        for result in nli_results
        if result.label == NLILabel.CONTRADICTED
        or (
            result.label == NLILabel.NEUTRAL
            and result.neutral_prob > neutral_threshold
        )
    ]
    return {
        str(result.claim_id): span
        for result, span in zip(unsupported_results, spans_payload, strict=False)
    }


def _to_claim_result(
    claim: AtomicClaim,
    result: NLIResult,
    hallucinated_span: dict | None,
) -> ClaimResult:
    confidence = max(
        result.entailment_prob,
        result.neutral_prob,
        result.contradiction_prob,
    )
    return ClaimResult(
        claim_text=claim.text,
        label=ClaimLabel(result.label.value),
        confidence=confidence,
        evidence_span=None,
        hallucinated_span=hallucinated_span,
    )


def _faithfulness_score(nli_results: list[NLIResult]) -> float:
    if not nli_results:
        return 1.0
    entailed = sum(result.entailment_prob for result in nli_results)
    return entailed / len(nli_results)


def _verdict(nli_results: list[NLIResult]) -> VerificationVerdict:
    if any(result.label == NLILabel.CONTRADICTED for result in nli_results):
        return VerificationVerdict.HALLUCINATED
    if any(result.label == NLILabel.NEUTRAL for result in nli_results):
        return VerificationVerdict.UNCERTAIN
    return VerificationVerdict.FAITHFUL


__all__ = [
    "CLAIMS_KEY",
    "INPUT_KEY",
    "NLI_RESULTS_KEY",
    "RESULT_KEY",
    "SPANS_KEY",
    "VERIFICATION_JOBS_TOTAL",
    "extract_claims_task",
    "finalize_verification_task",
    "localize_spans_task",
    "mark_verification_failed_task",
    "purge_old_jobs_task",
    "run_verification_job",
    "score_claims_task",
]
