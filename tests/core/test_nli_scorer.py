from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest

from core.nli_scorer import NLIScorer
from core.schemas import AtomicClaim, NLILabel


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.get_calls = 0
        self.set_calls = 0

    async def get(self, key: str) -> str | None:
        self.get_calls += 1
        return self.values.get(key)

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.set_calls += 1
        self.ttls[key] = ttl
        self.values[key] = value


class FakeNLIScorer(NLIScorer):
    def __init__(self, probabilities: list[dict[str, float]], redis_client: FakeRedis) -> None:
        super().__init__(settings=fake_settings(), redis_client=redis_client)
        self.probabilities = probabilities
        self.inference_calls = 0
        self.batch_sizes: list[int] = []

    def _batch_infer_with_batch_size(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
    ) -> list[dict[str, float]]:
        self.inference_calls += 1
        self.batch_sizes.append(batch_size)
        return self.probabilities[: len(pairs)]


def fake_settings() -> Any:
    return SimpleNamespace(
        model_name="microsoft/deberta-v3-large-mnli",
        model_revision="main",
        model_max_length=512,
        nli_batch_size=16,
        entailment_threshold=0.7,
        contradiction_threshold=0.6,
        redis_url="redis://localhost:6379/0",
    )


def claim(index: int, text: str) -> AtomicClaim:
    return AtomicClaim(
        claim_id=UUID(f"123e4567-e89b-12d3-a456-42661417{index:04d}"),
        text=text,
        source_sentence=text,
        position=index,
    )


@pytest.mark.asyncio
async def test_entailment_claim_directly_supported_by_source() -> None:
    scorer = FakeNLIScorer(
        [{"entailment": 0.92, "neutral": 0.06, "contradiction": 0.02}],
        FakeRedis(),
    )

    results = await scorer.score_claims(
        [claim(1, "Apollo 11 landed on the Moon on July 20, 1969.")],
        ["Apollo 11 landed on the Moon on July 20, 1969."],
    )

    assert results[0].label == NLILabel.ENTAILED
    assert results[0].entailment_prob == 0.92


@pytest.mark.asyncio
async def test_contradiction_claim_directly_contradicts_source() -> None:
    scorer = FakeNLIScorer(
        [{"entailment": 0.03, "neutral": 0.08, "contradiction": 0.89}],
        FakeRedis(),
    )

    results = await scorer.score_claims(
        [claim(2, "Apollo 11 landed on the Moon on July 21, 1969.")],
        ["Apollo 11 landed on the Moon on July 20, 1969."],
    )

    assert results[0].label == NLILabel.CONTRADICTED
    assert results[0].contradiction_prob == 0.89


@pytest.mark.asyncio
async def test_neutral_claim_plausible_but_not_mentioned_in_source() -> None:
    scorer = FakeNLIScorer(
        [{"entailment": 0.12, "neutral": 0.78, "contradiction": 0.10}],
        FakeRedis(),
    )

    results = await scorer.score_claims(
        [claim(3, "Neil Armstrong trained in Houston before Apollo 11.")],
        ["Apollo 11 landed on the Moon on July 20, 1969."],
    )

    assert results[0].label == NLILabel.NEUTRAL
    assert results[0].neutral_prob == 0.78


@pytest.mark.asyncio
async def test_cache_hit_second_call_returns_cached_result() -> None:
    redis = FakeRedis()
    scorer = FakeNLIScorer(
        [{"entailment": 0.92, "neutral": 0.06, "contradiction": 0.02}],
        redis,
    )
    claims = [claim(4, "Apollo 11 landed on the Moon on July 20, 1969.")]
    source_docs = ["Apollo 11 landed on the Moon on July 20, 1969."]

    first = await scorer.score_claims(claims, source_docs)
    second = await scorer.score_claims(claims, source_docs)

    assert second == first
    assert scorer.inference_calls == 1
    assert redis.set_calls == 1
    assert list(redis.ttls.values()) == [86_400]


@pytest.mark.asyncio
async def test_batch_processing_fifty_claims_without_error() -> None:
    probabilities = [
        {"entailment": 0.81, "neutral": 0.14, "contradiction": 0.05}
        for _ in range(50)
    ]
    scorer = FakeNLIScorer(probabilities, FakeRedis())
    claims = [claim(index + 10, f"Claim {index} is supported.") for index in range(50)]

    results = await scorer.score_claims(claims, [" ".join(claim.text for claim in claims)])

    assert len(results) == 50
    assert {result.label for result in results} == {NLILabel.ENTAILED}
    assert scorer.batch_sizes == [16]
