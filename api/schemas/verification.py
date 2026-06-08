from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]
NonEmptyDocuments = Annotated[list[NonEmptyString], Field(min_length=1)]


class JobStatus(StrEnum):
    """Lifecycle states for an asynchronous verification job."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class VerificationVerdict(StrEnum):
    """Overall faithfulness verdict returned by the verifier."""

    FAITHFUL = "FAITHFUL"
    HALLUCINATED = "HALLUCINATED"
    UNCERTAIN = "UNCERTAIN"


class ClaimLabel(StrEnum):
    """Natural-language inference label assigned to an individual claim."""

    ENTAILED = "ENTAILED"
    NEUTRAL = "NEUTRAL"
    CONTRADICTED = "CONTRADICTED"


class HallucinationSeverity(StrEnum):
    """Severity assigned to a localized hallucinated text span."""

    LOW = "LOW"
    MED = "MED"
    HIGH = "HIGH"


class VerificationOptions(BaseModel):
    """User-selectable controls for verification model behavior and response detail."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "model_id": "roberta-large-mnli",
                    "threshold": 0.75,
                    "max_claims": 25,
                    "localize": True,
                    "return_evidence": True,
                }
            ]
        },
    )

    model_id: NonEmptyString = Field(
        default="roberta-large-mnli",
        description="Identifier of the NLI model or verifier profile to use.",
    )
    threshold: Probability = Field(
        default=0.75,
        description="Minimum confidence required for a definitive claim label.",
    )
    max_claims: PositiveInt = Field(
        default=25,
        description="Maximum number of atomic claims to extract and score.",
    )
    localize: bool = Field(
        default=True,
        description="Whether to localize hallucinated spans in the LLM output.",
    )
    return_evidence: bool = Field(
        default=True,
        description="Whether to include source evidence spans in claim results.",
    )


class VerificationRequest(BaseModel):
    """Request payload for verifying an LLM output against source documents."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "source_documents": [
                        "The mission launched on July 16, 1969.",
                        "Apollo 11 landed on the Moon on July 20, 1969.",
                    ],
                    "llm_output": "Apollo 11 landed on the Moon in July 1969.",
                    "options": {
                        "model_id": "roberta-large-mnli",
                        "threshold": 0.75,
                        "max_claims": 10,
                        "localize": True,
                        "return_evidence": True,
                    },
                }
            ]
        },
    )

    source_documents: NonEmptyDocuments = Field(
        description="Source passages used as evidence for the verification run.",
    )
    llm_output: NonEmptyString = Field(
        description="Generated text whose claims should be checked for faithfulness.",
    )
    options: VerificationOptions = Field(
        default_factory=VerificationOptions,
        description="Verification controls for this request.",
    )


class VerificationJob(BaseModel):
    """API response describing an accepted asynchronous verification job."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "job_id": "123e4567-e89b-12d3-a456-426614174000",
                    "status": "QUEUED",
                    "created_at": "2026-06-08T12:00:00Z",
                    "eta_seconds": 30,
                }
            ]
        },
    )

    job_id: UUID = Field(description="Stable UUID assigned to the verification job.")
    status: JobStatus = Field(description="Current lifecycle state of the job.")
    created_at: datetime = Field(description="UTC timestamp when the job was created.")
    eta_seconds: NonNegativeInt = Field(
        description="Estimated number of seconds until the job completes.",
    )

    @field_validator("created_at")
    @classmethod
    def validate_created_at_timezone(cls, value: datetime) -> datetime:
        """Require timezone-aware timestamps and store them in UTC."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value.astimezone(UTC)


class VerificationJobPage(BaseModel):
    """Cursor-paginated list of verification jobs for the authenticated user."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "items": [
                        {
                            "job_id": "123e4567-e89b-12d3-a456-426614174000",
                            "status": "QUEUED",
                            "created_at": "2026-06-08T12:00:00Z",
                            "eta_seconds": 30,
                        }
                    ],
                    "next_cursor": "123e4567-e89b-12d3-a456-426614174000",
                }
            ]
        },
    )

    items: list[VerificationJob] = Field(description="Jobs in descending creation order.")
    next_cursor: UUID | None = Field(
        default=None,
        description="Cursor to pass to the next request, or null when no next page is known.",
    )


class APIError(BaseModel):
    """Structured error response emitted by API exception handlers."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "error": {
                        "code": "not_found",
                        "message": "Verification job was not found.",
                        "request_id": "5edc214f-fbd9-489f-9907-585f33264df7",
                    }
                }
            ]
        },
    )

    error: dict[str, str] = Field(description="Machine-readable error code and message.")


class EvidenceSpan(BaseModel):
    """Character span in a source document that supports or grounds a claim."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "source_doc_index": 1,
                    "char_start": 0,
                    "char_end": 48,
                    "text": "Apollo 11 landed on the Moon on July 20, 1969.",
                }
            ]
        },
    )

    source_doc_index: NonNegativeInt = Field(
        description="Zero-based index into the request source_documents list.",
    )
    char_start: NonNegativeInt = Field(
        description="Inclusive character offset where the evidence span starts.",
    )
    char_end: PositiveInt = Field(
        description="Exclusive character offset where the evidence span ends.",
    )
    text: NonEmptyString = Field(description="Text covered by the evidence span.")

    @model_validator(mode="after")
    def validate_span_order(self) -> Self:
        """Ensure evidence spans have a positive character width."""
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class HallucinatedSpan(BaseModel):
    """Character span in the LLM output that is likely unsupported or contradicted."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "char_start": 32,
                    "char_end": 51,
                    "text": "on July 21, 1969",
                    "severity": "HIGH",
                }
            ]
        },
    )

    char_start: NonNegativeInt = Field(
        description="Inclusive character offset where the hallucinated span starts.",
    )
    char_end: PositiveInt = Field(
        description="Exclusive character offset where the hallucinated span ends.",
    )
    text: NonEmptyString = Field(description="Text covered by the hallucinated span.")
    severity: HallucinationSeverity = Field(
        description="Estimated user-facing severity of the hallucinated span.",
    )

    @model_validator(mode="after")
    def validate_span_order(self) -> Self:
        """Ensure hallucinated spans have a positive character width."""
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class ClaimResult(BaseModel):
    """Verification outcome for one extracted atomic claim."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "claim_text": "Apollo 11 landed on the Moon in July 1969.",
                    "label": "ENTAILED",
                    "confidence": 0.94,
                    "evidence_span": {
                        "source_doc_index": 1,
                        "char_start": 0,
                        "char_end": 48,
                        "text": "Apollo 11 landed on the Moon on July 20, 1969.",
                    },
                    "hallucinated_span": None,
                }
            ]
        },
    )

    claim_text: NonEmptyString = Field(description="Atomic claim extracted from the LLM output.")
    label: ClaimLabel = Field(description="NLI label assigned to the claim.")
    confidence: Probability = Field(description="Model confidence for the assigned label.")
    evidence_span: EvidenceSpan | None = Field(
        default=None,
        description="Best matching source evidence span, when requested and available.",
    )
    hallucinated_span: HallucinatedSpan | None = Field(
        default=None,
        description="Localized hallucinated output span, when localization is available.",
    )


class VerificationResult(BaseModel):
    """Final verification result returned for a completed job."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "job_id": "123e4567-e89b-12d3-a456-426614174000",
                    "faithfulness_score": 0.91,
                    "verdict": "FAITHFUL",
                    "claims": [
                        {
                            "claim_text": "Apollo 11 landed on the Moon in July 1969.",
                            "label": "ENTAILED",
                            "confidence": 0.94,
                            "evidence_span": {
                                "source_doc_index": 1,
                                "char_start": 0,
                                "char_end": 48,
                                "text": "Apollo 11 landed on the Moon on July 20, 1969.",
                            },
                            "hallucinated_span": None,
                        }
                    ],
                    "processing_ms": 128.4,
                    "model_used": "roberta-large-mnli",
                }
            ]
        },
    )

    job_id: UUID = Field(description="Stable UUID assigned to the verification job.")
    faithfulness_score: Probability = Field(
        description="Aggregate faithfulness score, normalized from 0.0 to 1.0.",
    )
    verdict: VerificationVerdict = Field(description="Overall faithfulness verdict.")
    claims: list[ClaimResult] = Field(description="Per-claim verification outcomes.")
    processing_ms: NonNegativeFloat = Field(
        description="End-to-end processing latency in milliseconds.",
    )
    model_used: NonEmptyString = Field(description="Concrete model or verifier profile used.")


__all__ = [
    "ClaimLabel",
    "ClaimResult",
    "EvidenceSpan",
    "HallucinatedSpan",
    "HallucinationSeverity",
    "JobStatus",
    "APIError",
    "VerificationJob",
    "VerificationJobPage",
    "VerificationOptions",
    "VerificationRequest",
    "VerificationResult",
    "VerificationVerdict",
]
