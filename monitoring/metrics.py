from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, start_http_server
from prometheus_client import multiprocess
from prometheus_fastapi_instrumentator import Instrumentator

FAITHFULNESS_VERIFIER_JOBS_TOTAL = Counter(
    "faithfulness_verifier_jobs_total",
    "Verification jobs completed by terminal status and verdict.",
    ["status", "verdict"],
)

FAITHFULNESS_VERIFIER_NLI_LATENCY_SECONDS = Histogram(
    "faithfulness_verifier_nli_latency_seconds",
    "Latency for NLI inference batches.",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)

FAITHFULNESS_VERIFIER_CLAIM_COUNT = Histogram(
    "faithfulness_verifier_claim_count",
    "Number of atomic claims processed per verification job.",
    buckets=(0, 1, 2, 5, 10, 20, 50, 100),
)

FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL = Counter(
    "faithfulness_verifier_cache_hits_total",
    "Cache hits by verifier pipeline stage.",
    ["stage"],
)

FAITHFULNESS_VERIFIER_QUEUE_DEPTH = Gauge(
    "faithfulness_verifier_queue_depth",
    "Celery queue depth reported by worker inspect state.",
)

_instrumentator: Instrumentator | None = None
_queue_depth_registered = False
_metrics_server_started = False


def setup_metrics(app: FastAPI) -> None:
    """Expose HTTP and verifier metrics at /metrics."""
    global _instrumentator
    register_queue_depth_gauge()
    if _instrumentator is not None:
        return
    _instrumentator = Instrumentator(
        should_group_status_codes=True,
        should_ignore_untemplated=True,
        should_respect_env_var=False,
    )
    _instrumentator.instrument(app).expose(app, include_in_schema=False, endpoint="/metrics")


def register_queue_depth_gauge() -> None:
    global _queue_depth_registered
    if _queue_depth_registered:
        return
    FAITHFULNESS_VERIFIER_QUEUE_DEPTH.set_function(poll_celery_queue_depth)
    _queue_depth_registered = True


def start_metrics_server(port: int) -> None:
    global _metrics_server_started
    if _metrics_server_started:
        return
    register_queue_depth_gauge()
    registry = None
    multiproc_dir = os.getenv("PROMETHEUS_MULTIPROC_DIR")
    if multiproc_dir:
        _clear_multiprocess_files(multiproc_dir)
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
    start_http_server(port, registry=registry)
    _metrics_server_started = True


def mark_process_dead(pid: int) -> None:
    if os.getenv("PROMETHEUS_MULTIPROC_DIR"):
        multiprocess.mark_process_dead(pid)


def poll_celery_queue_depth() -> float:
    """Poll Celery inspect for active, reserved, and scheduled task counts."""
    try:
        from pipeline.celery_app import celery_app

        inspect = celery_app.control.inspect(timeout=0.5)
        active = inspect.active() or {}
        reserved = inspect.reserved() or {}
        scheduled = inspect.scheduled() or {}
    except Exception:
        return 0.0

    return float(
        _count_inspect_tasks(active)
        + _count_inspect_tasks(reserved)
        + _count_inspect_tasks(scheduled)
    )


def _count_inspect_tasks(payload: dict[str, Any]) -> int:
    total = 0
    for tasks in payload.values():
        if isinstance(tasks, list):
            total += len(tasks)
    return total


def _clear_multiprocess_files(path: str) -> None:
    try:
        for filename in os.listdir(path):
            if filename.endswith(".db"):
                os.remove(os.path.join(path, filename))
    except FileNotFoundError:
        os.makedirs(path, exist_ok=True)


__all__ = [
    "FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL",
    "FAITHFULNESS_VERIFIER_CLAIM_COUNT",
    "FAITHFULNESS_VERIFIER_JOBS_TOTAL",
    "FAITHFULNESS_VERIFIER_NLI_LATENCY_SECONDS",
    "FAITHFULNESS_VERIFIER_QUEUE_DEPTH",
    "poll_celery_queue_depth",
    "mark_process_dead",
    "register_queue_depth_gauge",
    "setup_metrics",
    "start_metrics_server",
]
