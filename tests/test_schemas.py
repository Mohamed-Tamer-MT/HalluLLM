from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import pytest
from pydantic import BaseModel

from api.schemas import (
    ClaimLabel,
    ClaimResult,
    EvidenceSpan,
    HallucinatedSpan,
    HallucinationSeverity,
    JobStatus,
    VerificationJob,
    VerificationOptions,
    VerificationRequest,
    VerificationResult,
    VerificationVerdict,
)
from core.schemas import AtomicClaim, NLILabel, NLIResult, SpanAttribution

JOB_ID = UUID("123e4567-e89b-12d3-a456-426614174000")
CLAIM_ID = UUID("123e4567-e89b-12d3-a456-426614174001")


def assert_json_round_trip(model: BaseModel) -> None:
    round_tripped = type(model).model_validate_json(model.model_dump_json())
    assert round_tripped == model


@pytest.mark.parametrize(
    "model",
    [
        VerificationOptions(
            model_id="roberta-large-mnli",
            threshold=0.75,
            max_claims=10,
            localize=True,
            return_evidence=True,
        ),
        VerificationRequest(
            source_documents=[
                "The mission launched on July 16, 1969.",
                "Apollo 11 landed on the Moon on July 20, 1969.",
            ],
            llm_output="Apollo 11 landed on the Moon in July 1969.",
            options=VerificationOptions(max_claims=10),
        ),
        VerificationJob(
            job_id=JOB_ID,
            status=JobStatus.QUEUED,
            created_at=datetime(2026, 6, 8, 12, 0, tzinfo=UTC),
            eta_seconds=30,
        ),
        EvidenceSpan(
            source_doc_index=1,
            char_start=0,
            char_end=48,
            text="Apollo 11 landed on the Moon on July 20, 1969.",
        ),
        HallucinatedSpan(
            char_start=32,
            char_end=51,
            text="on July 21, 1969",
            severity=HallucinationSeverity.HIGH,
        ),
        ClaimResult(
            claim_text="Apollo 11 landed on the Moon in July 1969.",
            label=ClaimLabel.ENTAILED,
            confidence=0.94,
            evidence_span=EvidenceSpan(
                source_doc_index=1,
                char_start=0,
                char_end=48,
                text="Apollo 11 landed on the Moon on July 20, 1969.",
            ),
            hallucinated_span=None,
        ),
        VerificationResult(
            job_id=JOB_ID,
            faithfulness_score=0.91,
            verdict=VerificationVerdict.FAITHFUL,
            claims=[
                ClaimResult(
                    claim_text="Apollo 11 landed on the Moon in July 1969.",
                    label=ClaimLabel.ENTAILED,
                    confidence=0.94,
                    evidence_span=EvidenceSpan(
                        source_doc_index=1,
                        char_start=0,
                        char_end=48,
                        text="Apollo 11 landed on the Moon on July 20, 1969.",
                    ),
                    hallucinated_span=None,
                )
            ],
            processing_ms=128.4,
            model_used="roberta-large-mnli",
        ),
        AtomicClaim(
            claim_id=CLAIM_ID,
            text="Apollo 11 landed on the Moon in July 1969.",
            source_sentence="Apollo 11 landed on the Moon in July 1969.",
            position=0,
        ),
        NLIResult(
            claim_id=CLAIM_ID,
            entailment_prob=0.94,
            neutral_prob=0.04,
            contradiction_prob=0.02,
            label=NLILabel.ENTAILED,
            latency_ms=42.7,
        ),
        SpanAttribution(
            claim_id=CLAIM_ID,
            token_start=4,
            token_end=8,
            attribution_scores=[0.12, 0.2, 0.31, 0.37],
        ),
    ],
)
def test_schema_json_round_trip(model: BaseModel) -> None:
    assert_json_round_trip(model)
