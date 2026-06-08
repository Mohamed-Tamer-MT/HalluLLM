from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(slots=True)
class DomainError(Exception):
    message: str

    code: ClassVar[str] = "domain_error"
    status_code: ClassVar[int] = 400


class AuthenticationFailed(DomainError):
    code = "authentication_failed"
    status_code = 401


class RateLimitExceeded(DomainError):
    code = "rate_limit_exceeded"
    status_code = 429


class ResourceNotFound(DomainError):
    code = "not_found"
    status_code = 404


class JobNotReady(DomainError):
    code = "job_not_ready"
    status_code = 202


class InvalidJobState(DomainError):
    code = "invalid_job_state"
    status_code = 409


class PayloadTooLarge(DomainError):
    code = "payload_too_large"
    status_code = 413


class DependencyUnavailable(DomainError):
    code = "dependency_unavailable"
    status_code = 503


__all__ = [
    "AuthenticationFailed",
    "DependencyUnavailable",
    "DomainError",
    "InvalidJobState",
    "JobNotReady",
    "PayloadTooLarge",
    "RateLimitExceeded",
    "ResourceNotFound",
]
