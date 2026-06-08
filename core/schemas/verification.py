from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[float, Field(ge=0.0)]
AttributionScores = Annotated[list[Probability], Field(min_length=1)]


class NLILabel(StrEnum):
    """Natural-language inference label assigned by the internal scorer."""

    ENTAILED = "ENTAILED"
    NEUTRAL = "NEUTRAL"
    CONTRADICTED = "CONTRADICTED"


class AtomicClaim(BaseModel):
    """A normalized factual claim extracted from generated text for scoring."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "claim_id": "123e4567-e89b-12d3-a456-426614174001",
                    "text": "Apollo 11 landed on the Moon in July 1969.",
                    "source_sentence": "Apollo 11 landed on the Moon in July 1969.",
                    "position": 0,
                }
            ]
        },
    )

    claim_id: UUID = Field(description="Stable UUID for this extracted claim.")
    text: NonEmptyString = Field(description="Atomic factual claim to verify.")
    source_sentence: NonEmptyString = Field(
        description="Original sentence from which the atomic claim was extracted.",
    )
    position: NonNegativeInt = Field(
        description="Zero-based position of the claim within the extracted claim sequence.",
    )


class NLIResult(BaseModel):
    """Raw NLI scorer output for a single atomic claim."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "claim_id": "123e4567-e89b-12d3-a456-426614174001",
                    "entailment_prob": 0.94,
                    "neutral_prob": 0.04,
                    "contradiction_prob": 0.02,
                    "label": "ENTAILED",
                    "latency_ms": 42.7,
                }
            ]
        },
    )

    claim_id: UUID = Field(description="UUID of the claim this score belongs to.")
    entailment_prob: Probability = Field(description="Normalized entailment probability.")
    neutral_prob: Probability = Field(description="Normalized neutral probability.")
    contradiction_prob: Probability = Field(description="Normalized contradiction probability.")
    label: NLILabel = Field(description="Thresholded NLI label.")
    latency_ms: NonNegativeFloat = Field(description="Scorer latency in milliseconds.")

    @model_validator(mode="after")
    def validate_probability_distribution(self) -> Self:
        """Ensure probabilities are normalized and confident labels match the maximum bucket."""
        total_prob = self.entailment_prob + self.neutral_prob + self.contradiction_prob
        if abs(total_prob - 1.0) > 1e-6:
            raise ValueError("NLI probabilities must sum to 1.0")

        label_to_prob = {
            NLILabel.ENTAILED: self.entailment_prob,
            NLILabel.NEUTRAL: self.neutral_prob,
            NLILabel.CONTRADICTED: self.contradiction_prob,
        }
        if self.label == NLILabel.NEUTRAL:
            return self
        if label_to_prob[self.label] != max(label_to_prob.values()):
            raise ValueError("label must match the highest NLI probability")
        return self


class SpanAttribution(BaseModel):
    """Token-level attribution scores for a claim span in generated text."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "claim_id": "123e4567-e89b-12d3-a456-426614174001",
                    "token_start": 4,
                    "token_end": 8,
                    "attribution_scores": [0.12, 0.2, 0.31, 0.37],
                }
            ]
        },
    )

    claim_id: UUID = Field(description="UUID of the claim this attribution belongs to.")
    token_start: NonNegativeInt = Field(
        description="Inclusive token offset where the attributed span starts.",
    )
    token_end: NonNegativeInt = Field(
        description="Exclusive token offset where the attributed span ends.",
    )
    attribution_scores: AttributionScores = Field(
        description="Per-token attribution scores aligned to the token span.",
    )

    @model_validator(mode="after")
    def validate_token_span(self) -> Self:
        """Ensure token offsets and attribution scores describe the same span."""
        if self.token_end <= self.token_start:
            raise ValueError("token_end must be greater than token_start")
        if len(self.attribution_scores) != self.token_end - self.token_start:
            raise ValueError("attribution_scores length must match token_end - token_start")
        return self


__all__ = [
    "AtomicClaim",
    "NLIResult",
    "NLILabel",
    "SpanAttribution",
]
