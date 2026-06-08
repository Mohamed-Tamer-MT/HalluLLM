from __future__ import annotations

import json
import logging
import sys
from collections.abc import Mapping
from typing import Any

from config.settings import Settings

try:
    import structlog
    from structlog.contextvars import (
        bind_contextvars as _structlog_bind_contextvars,
    )
    from structlog.contextvars import (
        clear_contextvars as _structlog_clear_contextvars,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised only without project deps installed.
    structlog = None  # type: ignore[assignment]
    _structlog_bind_contextvars = None
    _structlog_clear_contextvars = None


def bind_contextvars(**kwargs: Any) -> Mapping[str, Any] | None:
    if _structlog_bind_contextvars is None:
        return None
    return _structlog_bind_contextvars(**kwargs)


def clear_contextvars() -> None:
    if _structlog_clear_contextvars is None:
        return None
    _structlog_clear_contextvars()


def _required_fields(settings: Settings) -> Any:
    def processor(
        logger: Any,
        method_name: str,
        event_dict: dict[str, Any],
    ) -> dict[str, Any]:
        del logger, method_name
        event_dict.setdefault("job_id", None)
        event_dict.setdefault("trace_id", None)
        event_dict.setdefault("duration_ms", None)
        event_dict.setdefault("model_id", settings.model_id)
        return event_dict

    return processor


class JsonFallbackLogger:
    def __init__(self, name: str) -> None:
        self.logger = logging.getLogger(name)

    def info(self, event: str, **kwargs: Any) -> None:
        self.logger.info(json.dumps({"event": event, **kwargs}, default=str))

    def warning(self, event: str, **kwargs: Any) -> None:
        self.logger.warning(json.dumps({"event": event, **kwargs}, default=str))

    def error(self, event: str, **kwargs: Any) -> None:
        self.logger.error(json.dumps({"event": event, **kwargs}, default=str))

    def critical(self, event: str, **kwargs: Any) -> None:
        self.logger.critical(json.dumps({"event": event, **kwargs}, default=str))

    def exception(self, event: str, **kwargs: Any) -> None:
        self.logger.exception(json.dumps({"event": event, **kwargs}, default=str))


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(message)s",
        stream=sys.stdout,
        force=True,
    )
    if structlog is None:
        return

    renderer: Any
    if settings.environment == "prod":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _required_fields(settings),
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level)
        ),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> Any:
    if structlog is None:
        return JsonFallbackLogger(name)
    return structlog.get_logger(name)


__all__ = ["bind_contextvars", "clear_contextvars", "configure_logging", "get_logger"]
