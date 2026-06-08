"""Compatibility module for verification Celery tasks."""

from pipeline.tasks import (
    extract_claims_task,
    finalize_verification_task,
    localize_spans_task,
    mark_verification_failed_task,
    run_verification_job,
    score_claims_task,
)

verify_response = run_verification_job

__all__ = [
    "extract_claims_task",
    "finalize_verification_task",
    "localize_spans_task",
    "mark_verification_failed_task",
    "run_verification_job",
    "score_claims_task",
    "verify_response",
]
