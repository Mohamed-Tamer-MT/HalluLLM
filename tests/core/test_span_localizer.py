from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest

from api.schemas import HallucinationSeverity
from core.schemas import AtomicClaim, NLILabel, NLIResult
from core.span_localizer import SpanLocalizer


class FakeSpanLocalizer(SpanLocalizer):
    def __init__(self) -> None:
        super().__init__(settings=fake_settings())

    def _compute_attribution(self, nli_result: NLIResult, claim: AtomicClaim) -> list[float]:
        return [1.0]


class FakeAttributionLocalizer(SpanLocalizer):
    def __init__(self) -> None:
        super().__init__(settings=fake_settings())

    def _compute_integrated_gradients(
        self,
        nli_result: NLIResult,
        claim: AtomicClaim,
    ) -> list[float]:
        return self._normalize_scores([2.0, 3.0, 5.0])


def fake_settings() -> Any:
    return SimpleNamespace(
        model_id="microsoft/deberta-v3-large-mnli",
        model_name="microsoft/deberta-v3-large-mnli",
        model_revision="main",
        model_max_length=512,
        neutral_threshold=0.5,
    )


def claim(index: int, text: str, source_sentence: str | None = None) -> AtomicClaim:
    return AtomicClaim(
        claim_id=UUID(f"123e4567-e89b-12d3-a456-42661418{index:04d}"),
        text=text,
        source_sentence=source_sentence or text,
        position=index,
    )


def nli_result(
    atomic_claim: AtomicClaim,
    label: NLILabel,
    entailment: float,
    neutral: float,
    contradiction: float,
) -> NLIResult:
    return NLIResult(
        claim_id=atomic_claim.claim_id,
        entailment_prob=entailment,
        neutral_prob=neutral,
        contradiction_prob=contradiction,
        label=label,
        latency_ms=10.0,
    )


@pytest.mark.asyncio
async def test_exact_span_identified_when_claim_appears_verbatim_in_output() -> None:
    output = "Apollo 11 landed on the Moon on July 21, 1969. The crew returned safely."
    atomic_claim = claim(1, "Apollo 11 landed on the Moon on July 21, 1969.")
    result = nli_result(atomic_claim, NLILabel.CONTRADICTED, 0.02, 0.03, 0.95)

    spans = await FakeSpanLocalizer().localize([result], [atomic_claim], output)

    assert len(spans) == 1
    assert spans[0].char_start == 0
    assert spans[0].char_end == len(atomic_claim.text)
    assert spans[0].text == atomic_claim.text
    assert spans[0].severity == HallucinationSeverity.HIGH


@pytest.mark.asyncio
async def test_partial_match_when_claim_is_paraphrase_of_sentence_in_output() -> None:
    output = "Marie Curie received the Nobel Prize in Chemistry in 1911."
    atomic_claim = claim(
        2,
        "Marie Curie won the 1911 Nobel Prize in Chemistry.",
        source_sentence=output,
    )
    result = nli_result(atomic_claim, NLILabel.NEUTRAL, 0.20, 0.72, 0.08)

    spans = await FakeSpanLocalizer().localize([result], [atomic_claim], output)

    assert len(spans) == 1
    assert spans[0].char_start >= 0
    assert spans[0].char_end <= len(output)
    assert "Marie Curie" in spans[0].text
    assert "Nobel Prize in Chemistry" in spans[0].text
    assert spans[0].severity == HallucinationSeverity.LOW


def test_attribution_scores_sum_approximately_to_one() -> None:
    atomic_claim = claim(3, "Apollo 11 landed on July 21.")
    result = nli_result(atomic_claim, NLILabel.CONTRADICTED, 0.03, 0.07, 0.90)

    scores = FakeAttributionLocalizer()._compute_attribution(result, atomic_claim)

    assert scores == pytest.approx([0.2, 0.3, 0.5])
    assert sum(scores) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_no_spans_returned_for_entailed_claims() -> None:
    output = "Apollo 11 landed on the Moon on July 20, 1969."
    atomic_claim = claim(4, output)
    result = nli_result(atomic_claim, NLILabel.ENTAILED, 0.94, 0.04, 0.02)

    spans = await FakeSpanLocalizer().localize([result], [atomic_claim], output)

    assert spans == []
