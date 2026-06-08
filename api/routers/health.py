from __future__ import annotations

from typing import Annotated

import httpx
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from starlette.responses import JSONResponse


class HealthResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str = Field(description="Liveness status for this API process.")


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str = Field(description="Aggregate readiness status.")
    checks: dict[str, str] = Field(description="Per-dependency readiness states.")


router = APIRouter(tags=["health"])


@router.get(
    "/healthz",
    response_model=HealthResponse,
    summary="Liveness probe",
    description="Returns ok when the API process is alive.",
    responses={200: {"description": "The API process is alive."}},
)
async def healthz() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get(
    "/readyz",
    response_model=ReadinessResponse,
    summary="Readiness probe",
    description="Checks PostgreSQL, Redis, and model-server reachability.",
    responses={
        200: {"description": "All dependencies are reachable."},
        503: {"description": "One or more dependencies are unavailable."},
    },
)
async def readyz(
    request: Annotated[Request, "FastAPI request context"],
) -> ReadinessResponse | JSONResponse:
    checks: dict[str, str] = {}

    try:
        async with request.app.state.session_factory() as session:
            await session.execute(text("select 1"))
        checks["db"] = "ok"
    except Exception:
        checks["db"] = "unavailable"

    try:
        await request.app.state.redis.ping()
        checks["redis"] = "ok"
    except Exception:
        checks["redis"] = "unavailable"

    settings = request.app.state.settings
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{settings.model_server_url.rstrip('/')}/health")
            response.raise_for_status()
        checks["model_server"] = "ok"
    except Exception:
        checks["model_server"] = "unavailable"

    if any(status != "ok" for status in checks.values()):
        return JSONResponse(
            status_code=503,
            content=ReadinessResponse(status="unavailable", checks=checks).model_dump(),
        )

    return ReadinessResponse(status="ok", checks=checks)


__all__ = ["HealthResponse", "ReadinessResponse", "router"]
