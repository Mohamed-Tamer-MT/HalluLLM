from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import DateTime, Float, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship, synonym

from storage.models.base import Base
from storage.models.types import GUID, jsonb_type


class VerificationJobORM(Base):
    __tablename__ = "verification_jobs"
    __table_args__ = (
        Index("ix_verification_jobs_status", "status"),
        Index("ix_verification_jobs_api_key_id", "api_key_id"),
        Index("ix_verification_jobs_created_at", "created_at"),
        # Compatibility indexes for existing API ownership helpers.
        Index("ix_verification_jobs_api_key_hash", "api_key_hash"),
        Index("ix_verification_jobs_user_id", "user_id"),
    )

    id: Mapped[UUID] = mapped_column(GUID(), primary_key=True, default=uuid4)
    api_key_id: Mapped[UUID | None] = mapped_column(
        GUID(),
        ForeignKey("api_keys.id", ondelete="SET NULL"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    processing_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    options: Mapped[dict[str, Any]] = mapped_column(jsonb_type, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Compatibility fields used by the pre-existing API/pipeline code.
    api_key_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_id: Mapped[str | None] = mapped_column(String(128), nullable=True)

    api_key = relationship("ApiKeyORM", backref="verification_jobs")
    result_record: Mapped[VerificationResultORM | None] = relationship(
        "VerificationResultORM",
        back_populates="job",
        cascade="all, delete-orphan",
        lazy="selectin",
        uselist=False,
    )
    claim_records: Mapped[list[ClaimORM]] = relationship(
        "ClaimORM",
        back_populates="job",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    job_id = synonym("id")
    request_payload = synonym("options")

    @property
    def result(self) -> dict[str, Any] | None:
        if self.result_record is None:
            return None
        payload = self.result_record.to_dict(processing_ms=self.processing_ms)
        payload.setdefault("job_id", str(self.id))
        return payload

    @result.setter
    def result(self, value: dict[str, Any] | None) -> None:
        if value is None:
            self.result_record = None
            self.claim_records = []
            self.processing_ms = None
            return

        processing_ms = value.get("processing_ms")
        self.processing_ms = float(processing_ms) if processing_ms is not None else None
        claims = list(value.get("claims") or [])
        if self.result_record is None:
            self.result_record = VerificationResultORM(
                job_id=self.id,
                faithfulness_score=float(value["faithfulness_score"]),
                verdict=str(value["verdict"]),
                claims=claims,
                model_used=str(value["model_used"]),
            )
        else:
            self.result_record.faithfulness_score = float(value["faithfulness_score"])
            self.result_record.verdict = str(value["verdict"])
            self.result_record.claims = claims
            self.result_record.model_used = str(value["model_used"])
        self.claim_records = [
            ClaimORM(
                job_id=self.id,
                text=str(claim.get("claim_text") or claim.get("text") or ""),
                label=str(claim.get("label") or ""),
                confidence=float(claim.get("confidence") or 0.0),
                evidence=claim.get("evidence") or claim.get("evidence_span"),
                hallucinated_span=claim.get("hallucinated_span"),
            )
            for claim in claims
        ]


class VerificationResultORM(Base):
    __tablename__ = "verification_results"

    job_id: Mapped[UUID] = mapped_column(
        GUID(),
        ForeignKey("verification_jobs.id", ondelete="CASCADE"),
        primary_key=True,
    )
    faithfulness_score: Mapped[float] = mapped_column(Float, nullable=False)
    verdict: Mapped[str] = mapped_column(String(32), nullable=False)
    claims: Mapped[list[dict[str, Any]]] = mapped_column(jsonb_type, nullable=False, default=list)
    model_used: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )

    job: Mapped[VerificationJobORM] = relationship(
        "VerificationJobORM",
        back_populates="result_record",
    )

    def to_dict(self, processing_ms: float | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": str(self.job_id),
            "faithfulness_score": self.faithfulness_score,
            "verdict": self.verdict,
            "claims": self.claims,
            "model_used": self.model_used,
        }
        if processing_ms is not None:
            payload["processing_ms"] = processing_ms
        return payload


class ClaimORM(Base):
    __tablename__ = "claims"
    __table_args__ = (Index("ix_claims_job_id", "job_id"),)

    id: Mapped[UUID] = mapped_column(GUID(), primary_key=True, default=uuid4)
    job_id: Mapped[UUID] = mapped_column(
        GUID(),
        ForeignKey("verification_jobs.id", ondelete="CASCADE"),
        nullable=False,
    )
    text: Mapped[str] = mapped_column(String, nullable=False)
    label: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    evidence: Mapped[dict[str, Any] | None] = mapped_column(jsonb_type, nullable=True)
    hallucinated_span: Mapped[dict[str, Any] | None] = mapped_column(jsonb_type, nullable=True)

    job: Mapped[VerificationJobORM] = relationship(
        "VerificationJobORM",
        back_populates="claim_records",
    )


VerificationJobRecord = VerificationJobORM


__all__ = ["ClaimORM", "VerificationJobORM", "VerificationJobRecord", "VerificationResultORM"]
