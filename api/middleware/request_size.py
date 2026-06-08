from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from api.exceptions import PayloadTooLarge
from api.middleware.auth import error_response

MAX_SOURCE_DOCUMENTS_BYTES = 100 * 1024
MAX_LLM_OUTPUT_BYTES = 10 * 1024


def utf8_size(value: str) -> int:
    return len(value.encode("utf-8"))


def source_documents_size(payload: dict[str, Any]) -> int:
    documents = payload.get("source_documents")
    if not isinstance(documents, list):
        return 0
    return sum(utf8_size(document) for document in documents if isinstance(document, str))


class RequestSizeMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.method != "POST" or request.url.path != "/v1/verify":
            return await call_next(request)

        body = await request.body()
        request_id = getattr(request.state, "request_id", None)
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return await call_next(request)
        if not isinstance(payload, dict):
            return await call_next(request)

        documents_size = source_documents_size(payload)
        llm_output = payload.get("llm_output")
        llm_output_size = utf8_size(llm_output) if isinstance(llm_output, str) else 0

        if documents_size > MAX_SOURCE_DOCUMENTS_BYTES:
            return error_response(
                PayloadTooLarge("Total source_documents size must not exceed 100KB."),
                request_id,
            )
        if llm_output_size > MAX_LLM_OUTPUT_BYTES:
            return error_response(
                PayloadTooLarge("llm_output size must not exceed 10KB."),
                request_id,
            )

        return await call_next(request)


__all__ = [
    "MAX_LLM_OUTPUT_BYTES",
    "MAX_SOURCE_DOCUMENTS_BYTES",
    "RequestSizeMiddleware",
    "source_documents_size",
]
