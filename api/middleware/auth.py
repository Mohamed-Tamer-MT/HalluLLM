from __future__ import annotations

import hashlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import uuid4

from fastapi import Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from api.exceptions import AuthenticationFailed, DomainError, RateLimitExceeded
from storage.repos.api_keys import get_active_api_key

RATE_LIMIT_REQUESTS = 100
RATE_LIMIT_WINDOW_SECONDS = 60


@dataclass(frozen=True, slots=True)
class APIKeyPrincipal:
    key_hash: str
    user_id: str


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def error_response(exc: DomainError, request_id: str | None = None) -> JSONResponse:
    headers = {"WWW-Authenticate": "APIKey"} if exc.status_code == 401 else None
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "request_id": request_id or "",
            }
        },
        headers=headers,
    )


async def authenticate_api_key(
    api_key: str | None,
    session_factory: async_sessionmaker[AsyncSession],
) -> APIKeyPrincipal:
    if not api_key:
        raise AuthenticationFailed("Missing X-API-Key header.")
    key_hash = hash_api_key(api_key)
    record = await get_active_api_key(key_hash, session_factory=session_factory)
    if record is None:
        raise AuthenticationFailed("Invalid API key.")
    return APIKeyPrincipal(key_hash=key_hash, user_id=record.user_id)


async def enforce_rate_limit(
    redis: Redis,
    principal: APIKeyPrincipal,
    limit: int = RATE_LIMIT_REQUESTS,
    window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
) -> None:
    now_ms = int(time.time() * 1000)
    window_start_ms = now_ms - (window_seconds * 1000)
    redis_key = f"rate_limit:api_key:{principal.key_hash}"
    member = f"{now_ms}:{uuid4()}"
    async with redis.pipeline(transaction=True) as pipe:
        pipe.zremrangebyscore(redis_key, 0, window_start_ms)
        pipe.zadd(redis_key, {member: now_ms})
        pipe.zcard(redis_key)
        pipe.expire(redis_key, window_seconds)
        results = await pipe.execute()
    request_count = int(results[2])
    if request_count > limit:
        raise RateLimitExceeded("API key rate limit exceeded.")


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: ASGIApp,
        public_path_prefixes: tuple[str, ...] = (
            "/healthz",
            "/readyz",
            "/docs",
            "/redoc",
            "/openapi.json",
        ),
    ) -> None:
        super().__init__(app)
        self.public_path_prefixes = public_path_prefixes

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.method == "OPTIONS" or request.url.path.startswith(self.public_path_prefixes):
            return await call_next(request)

        request_id = getattr(request.state, "request_id", None)
        try:
            session_factory = request.app.state.session_factory
            redis = request.app.state.redis
            principal = await authenticate_api_key(
                request.headers.get("X-API-Key"),
                session_factory=session_factory,
            )
            await enforce_rate_limit(redis, principal)
        except DomainError as exc:
            return error_response(exc, request_id)

        request.state.principal = principal
        return await call_next(request)


def get_current_principal(request: Request) -> APIKeyPrincipal:
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, APIKeyPrincipal):
        raise AuthenticationFailed("Authentication context is unavailable.")
    return principal


__all__ = [
    "APIKeyAuthMiddleware",
    "APIKeyPrincipal",
    "authenticate_api_key",
    "enforce_rate_limit",
    "get_current_principal",
    "hash_api_key",
]
