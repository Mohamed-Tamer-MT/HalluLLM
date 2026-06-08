from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, Response

from api.exceptions import DomainError
from api.middleware.auth import APIKeyAuthMiddleware
from api.middleware.request_size import RequestSizeMiddleware
from api.routers.health import router as health_router
from api.routers.verification import router as verification_router
from config.logging import bind_contextvars, clear_contextvars, configure_logging, get_logger
from config.settings import get_settings
from monitoring.metrics import setup_metrics
from monitoring.tracing import instrument_sqlalchemy, setup_tracing
from storage.db import make_engine, make_session_factory
from storage.redis_client import make_redis_client

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings)
    app.state.settings = settings

    engine = make_engine(settings)
    instrument_sqlalchemy(engine.sync_engine)
    app.state.db_engine = engine
    app.state.session_factory = make_session_factory(settings, engine=engine)
    app.state.redis = make_redis_client(settings)

    await warm_model_server(settings.model_server_url)
    try:
        yield
    finally:
        await app.state.redis.aclose()
        await engine.dispose()


async def warm_model_server(model_server_url: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            await client.get(f"{model_server_url.rstrip('/')}/health")
    except Exception as exc:
        logger.warning("model_server.warmup_failed", error=str(exc))


def error_payload(code: str, message: str, request: Request) -> dict[str, dict[str, str]]:
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": getattr(request.state, "request_id", ""),
        }
    }


async def domain_exception_handler(request: Request, exc: DomainError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=error_payload(exc.code, exc.message, request),
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content=error_payload("validation_error", str(exc), request),
    )


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=error_payload("http_error", str(exc.detail), request),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("request.unhandled_exception", error=str(exc))
    return JSONResponse(
        status_code=500,
        content=error_payload("internal_server_error", "Internal server error.", request),
    )


def create_app(*, enable_auth: bool = True) -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="API for asynchronous LLM output faithfulness verification.",
        lifespan=lifespan,
    )
    setup_tracing(settings, app)
    setup_metrics(app)

    app.add_exception_handler(DomainError, cast(Any, domain_exception_handler))
    app.add_exception_handler(RequestValidationError, cast(Any, validation_exception_handler))
    app.add_exception_handler(StarletteHTTPException, cast(Any, http_exception_handler))
    app.add_exception_handler(Exception, unhandled_exception_handler)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestSizeMiddleware)
    if enable_auth:
        app.add_middleware(APIKeyAuthMiddleware)

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        request.state.request_id = request_id
        bind_contextvars(
            request_id=request_id,
            trace_id=request_id,
            model_id=settings.model_id,
        )
        started_at = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_ms = (time.perf_counter() - started_at) * 1000.0
            logger.info(
                "request.completed",
                method=request.method,
                path=request.url.path,
                status_code=status_code,
                duration_ms=round(duration_ms, 2),
                client=request.client.host if request.client else None,
            )
            clear_contextvars()

    @app.middleware("http")
    async def request_id_response_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        request_id = getattr(request.state, "request_id", None)
        if request_id:
            response.headers["X-Request-ID"] = request_id
        return response

    app.include_router(health_router)
    app.include_router(verification_router)
    return app


app = create_app()


__all__ = ["app", "create_app", "lifespan"]
