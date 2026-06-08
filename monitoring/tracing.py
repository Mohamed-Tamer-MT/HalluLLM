from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from config.logging import get_logger
from config.settings import Settings

logger = get_logger(__name__)

_tracing_configured = False
_fastapi_instrumented = False
_redis_instrumented = False
_sqlalchemy_engines: set[int] = set()


def setup_tracing(settings: Settings, app: FastAPI | None = None) -> None:
    """Configure OTLP tracing and auto-instrument supported libraries."""
    global _tracing_configured
    if not settings.otel_traces_enabled:
        return

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import SERVICE_NAME, Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except Exception as exc:
        logger.warning("tracing.dependencies_missing", error=str(exc))
        return

    if not _tracing_configured:
        resource = Resource.create({SERVICE_NAME: settings.otel_service_name})
        provider = TracerProvider(resource=resource)
        exporter_kwargs = (
            {"endpoint": settings.otel_exporter_otlp_endpoint}
            if settings.otel_exporter_otlp_endpoint
            else {}
        )
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(**exporter_kwargs)))
        trace.set_tracer_provider(provider)
        _tracing_configured = True

    instrument_redis()
    if app is not None:
        instrument_fastapi(app)


def instrument_fastapi(app: FastAPI) -> None:
    global _fastapi_instrumented
    if _fastapi_instrumented:
        return
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
        _fastapi_instrumented = True
    except Exception as exc:
        logger.warning("tracing.fastapi_instrumentation_failed", error=str(exc))


def instrument_sqlalchemy(engine: Any) -> None:
    engine_id = id(engine)
    if engine_id in _sqlalchemy_engines:
        return
    try:
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

        SQLAlchemyInstrumentor().instrument(engine=engine)
        _sqlalchemy_engines.add(engine_id)
    except Exception as exc:
        logger.warning("tracing.sqlalchemy_instrumentation_failed", error=str(exc))


def instrument_redis() -> None:
    global _redis_instrumented
    if _redis_instrumented:
        return
    instrumentors = (
        ("opentelemetry.instrumentation.redis", "RedisInstrumentor"),
        ("opentelemetry.instrumentation.aioredis", "AioRedisInstrumentor"),
    )
    for module_name, class_name in instrumentors:
        try:
            module = __import__(module_name, fromlist=[class_name])
            getattr(module, class_name)().instrument()
            _redis_instrumented = True
            return
        except Exception:
            continue
    logger.warning("tracing.redis_instrumentation_unavailable")


__all__ = [
    "instrument_fastapi",
    "instrument_redis",
    "instrument_sqlalchemy",
    "setup_tracing",
]
