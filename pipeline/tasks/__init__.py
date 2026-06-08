from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any
from uuid import UUID

from celery import Task
from prometheus_client import Counter

from api.schemas import (
    ClaimLabel,
    ClaimResult,
    VerificationOptions,
    VerificationResult,
    VerificationVerdict,
)
from config.settings import get_settings
from core.claim_extractor import ClaimExtractor
from core.nli_scorer import NLIScorer
from core.schemas import AtomicClaim, NLILabel, NLIResult
from core.span_localizer import SpanLocalizer
from pipeline.celery_app import celery_app
from storage.redis_client import make_redis_client
from storage.repos.verification_jobs import (
    STATUS_ERROR,
    mark_failed,
    mark_processing,
    persist_result,
)

logger = logging.getLogger(__name__)

VERIFICATION_JOBS_TOTAL = Counter(
    "verification_jobs_total",
    "Total verification jobs processed by terminal status.",
    ["status"],
)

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


@celery_app.task(
    bind=True,
    max_retries=3,
    acks_late=True,
    name="pipeline.tasks.run_verification_job",
)
def run_verification_job(self: Task, job_id: str) -> dict[str, str]:
    try:
        _run(mark_processing(job_id))
        _run(_load_input(job_id))
        from pipeline.orchestrator import build_verification_canvas

        async_result = build_verification_canvas(job_id).apply_async()
        return {
            "job_id": job_id,
            "status": "PROCESSING",
            "canvas_id": async_result.id,
        }
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        if self.request.retries >= self.max_retries:
            _run(mark_failed(job_id, str(exc), status=STATUS_ERROR))
            logger.critical("Verification job %s exhausted retries: %s", job_id, exc)
            VERIFICATION_JOBS_TOTAL.labels(status="failed").inc()
            return {"job_id": job_id, "status": STATUS_ERROR, "error": str(exc)}
        raise self.retry(exc=exc, countdown=2**self.request.retries) from exc


@celery_app.task(name="pipeline.tasks.extract_claims_task")
def extract_claims_task(job_id: str, text: str, options: dict) -> list[dict]:
    async def _extract() -> list[dict]:
        await mark_processing(job_id)
        payload = await _load_input(job_id)
        resolved_text = str(payload.get("llm_output") or text)
        resolved_options = VerificationOptions.model_validate(payload.get("options") or options)
        claims = await ClaimExtractor().extract(resolved_text, resolved_options)
        serialized_claims = [claim.model_dump(mode="json") for claim in claims]
        await _redis_set_json(job_id, CLAIMS_KEY, serialized_claims)
        return serialized_claims

    try:
        return _run(_extract())
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        raise


@celery_app.task(name="pipeline.tasks.score_claims_task")
def score_claims_task(
    job_id: str,
    claims: list[dict],
    source_docs: list[str],
) -> list[dict]:
    async def _score() -> list[dict]:
        await mark_processing(job_id)
        payload = await _load_input(job_id)
        cached_claims = await _redis_get_json(job_id, CLAIMS_KEY)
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

    try:
        return _run(_score())
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        raise


@celery_app.task(name="pipeline.tasks.localize_spans_task")
def localize_spans_task(
    job_id: str,
    nli_results: list[dict],
    claims: list[dict],
) -> list[dict]:
    async def _localize() -> list[dict]:
        await mark_processing(job_id)
        payload = await _load_input(job_id)
        cached_results = await _redis_get_json(job_id, NLI_RESULTS_KEY)
        cached_claims = await _redis_get_json(job_id, CLAIMS_KEY)
        resolved_results = cached_results if isinstance(cached_results, list) else nli_results
        resolved_claims = cached_claims if isinstance(cached_claims, list) else claims
        spans = await SpanLocalizer().localize(
            [NLIResult.model_validate(result) for result in resolved_results],
            [AtomicClaim.model_validate(claim) for claim in resolved_claims],
            str(payload.get("llm_output") or ""),
        )
        serialized_spans = [span.model_dump(mode="json") for span in spans]
        await _redis_set_json(job_id, SPANS_KEY, serialized_spans)
        return serialized_spans

    try:
        return _run(_localize())
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        raise


@celery_app.task(name="pipeline.tasks.finalize_verification_task")
def finalize_verification_task(_header_result: Any, job_id: str) -> dict:
    async def _finalize() -> dict:
        started_at = time.perf_counter()
        payload = await _load_input(job_id)
        claims_payload = await _redis_get_json(job_id, CLAIMS_KEY) or []
        nli_payload = await _redis_get_json(job_id, NLI_RESULTS_KEY) or []
        spans_payload = await _redis_get_json(job_id, SPANS_KEY) or []

        claims = [AtomicClaim.model_validate(claim) for claim in claims_payload]
        nli_results = [NLIResult.model_validate(result) for result in nli_payload]
        span_by_claim_id = _map_spans_to_claims(nli_results, spans_payload)
        claim_results = [
            _to_claim_result(claim, result, span_by_claim_id.get(str(claim.claim_id)))
            for claim, result in zip(claims, nli_results, strict=True)
        ]
        result = VerificationResult(
            job_id=UUID(job_id),
            faithfulness_score=_faithfulness_score(nli_results),
            verdict=_verdict(nli_results),
            claims=claim_results,
            processing_ms=(time.perf_counter() - started_at) * 1000.0,
            model_used=str(payload.get("options", {}).get("model_id") or get_settings().model_id),
        )
        serialized_result = result.model_dump(mode="json")
        await _redis_set_json(job_id, RESULT_KEY, serialized_result)
        await persist_result(job_id, serialized_result)
        VERIFICATION_JOBS_TOTAL.labels(status="success").inc()
        return serialized_result

    try:
        return _run(_finalize())
    except Exception as exc:
        _run(mark_failed(job_id, str(exc)))
        VERIFICATION_JOBS_TOTAL.labels(status="failed").inc()
        raise


@celery_app.task(name="pipeline.tasks.mark_verification_failed_task")
def mark_verification_failed_task(request: Any, exc: Any, traceback: Any, job_id: str) -> None:
    del request, traceback
    _run(mark_failed(job_id, str(exc)))
    VERIFICATION_JOBS_TOTAL.labels(status="failed").inc()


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
    "run_verification_job",
    "score_claims_task",
]
