from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from storage.models import ClaimORM, VerificationJobORM, VerificationResultORM


class ResultRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def save(
        self,
        *,
        job_id: UUID | str,
        faithfulness_score: float,
        verdict: str,
        claims: list[dict[str, Any]],
        model_used: str,
    ) -> VerificationResultORM:
        resolved_job_id = UUID(str(job_id))
        record = await self.session.get(VerificationResultORM, resolved_job_id)
        if record is None:
            record = VerificationResultORM(
                job_id=resolved_job_id,
                faithfulness_score=faithfulness_score,
                verdict=verdict,
                claims=claims,
                model_used=model_used,
            )
            self.session.add(record)
        else:
            record.faithfulness_score = faithfulness_score
            record.verdict = verdict
            record.claims = claims
            record.model_used = model_used

        job = await self.session.get(VerificationJobORM, resolved_job_id)
        if job is not None:
            job.claim_records = [
                ClaimORM(
                    job_id=resolved_job_id,
                    text=str(claim.get("claim_text") or claim.get("text") or ""),
                    label=str(claim.get("label") or ""),
                    confidence=float(claim.get("confidence") or 0.0),
                    evidence=claim.get("evidence") or claim.get("evidence_span"),
                    hallucinated_span=claim.get("hallucinated_span"),
                )
                for claim in claims
            ]

        await self.session.commit()
        await self.session.refresh(record)
        return record

    async def get_by_job_id(self, job_id: UUID | str) -> VerificationResultORM | None:
        result = await self.session.execute(
            select(VerificationResultORM).where(VerificationResultORM.job_id == UUID(str(job_id)))
        )
        return result.scalar_one_or_none()


__all__ = ["ResultRepository"]
