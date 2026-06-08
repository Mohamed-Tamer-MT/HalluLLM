from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import pytest

import core.claim_extractor as claim_extractor_module
from api.schemas import VerificationOptions
from core.claim_extractor import ClaimExtractor


class FakeLiteLLM:
    def __init__(self, payload: list[dict[str, Any]] | None = None, fail: bool = False) -> None:
        self.payload = payload or []
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def acompletion(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("provider unavailable")
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({"claims": self.payload}),
                    }
                }
            ]
        }


@pytest.mark.asyncio
async def test_extracts_multi_sentence_output_with_five_or_more_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = (
        "Apollo 11 launched on July 16, 1969. It landed on the Moon on July 20, "
        "1969. Neil Armstrong and Buzz Aldrin walked on the lunar surface."
    )
    payload = [
        {
            "claim_text": "Apollo 11 launched on July 16, 1969.",
            "source_sentence": "Apollo 11 launched on July 16, 1969.",
            "position_hint": 0,
        },
        {
            "claim_text": "Apollo 11 landed on the Moon on July 20, 1969.",
            "source_sentence": "It landed on the Moon on July 20, 1969.",
            "position_hint": 1,
        },
        {
            "claim_text": "Neil Armstrong walked on the lunar surface.",
            "source_sentence": "Neil Armstrong and Buzz Aldrin walked on the lunar surface.",
            "position_hint": 2,
        },
        {
            "claim_text": "Buzz Aldrin walked on the lunar surface.",
            "source_sentence": "Neil Armstrong and Buzz Aldrin walked on the lunar surface.",
            "position_hint": 3,
        },
        {
            "claim_text": "Apollo 11 was a Moon mission.",
            "source_sentence": "It landed on the Moon on July 20, 1969.",
            "position_hint": 4,
        },
    ]
    fake_litellm = FakeLiteLLM(payload)
    monkeypatch.setattr(claim_extractor_module, "litellm", fake_litellm)

    extractor = ClaimExtractor()
    claims = await extractor.extract(text, VerificationOptions(max_claims=10))
    repeated_claims = await extractor.extract(text, VerificationOptions(max_claims=10))

    assert len(claims) == 5
    assert [claim.position for claim in claims] == [0, 1, 2, 3, 4]
    assert all(isinstance(claim.claim_id, UUID) for claim in claims)
    assert [claim.claim_id for claim in claims] == [
        claim.claim_id for claim in repeated_claims
    ]


@pytest.mark.asyncio
async def test_pronoun_resolution_returns_self_contained_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = [
        {
            "claim_text": "Marie Curie discovered polonium.",
            "source_sentence": "Marie Curie discovered polonium.",
            "position_hint": 0,
        },
        {
            "claim_text": "Marie Curie won the 1911 Nobel Prize in Chemistry.",
            "source_sentence": "She won the 1911 Nobel Prize in Chemistry.",
            "position_hint": 1,
        },
    ]
    monkeypatch.setattr(claim_extractor_module, "litellm", FakeLiteLLM(payload))

    claims = await ClaimExtractor().extract(
        "Marie Curie discovered polonium. She won the 1911 Nobel Prize in Chemistry.",
        VerificationOptions(),
    )

    assert claims[1].text == "Marie Curie won the 1911 Nobel Prize in Chemistry."
    assert not claims[1].text.startswith("She ")


@pytest.mark.asyncio
async def test_compound_sentences_are_split_into_atomic_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = (
        "PostgreSQL is an open-source relational database, and it supports JSONB columns."
    )
    payload = [
        {
            "claim_text": "PostgreSQL is an open-source relational database.",
            "source_sentence": source,
            "position_hint": 0,
        },
        {
            "claim_text": "PostgreSQL supports JSONB columns.",
            "source_sentence": source,
            "position_hint": 1,
        },
    ]
    monkeypatch.setattr(claim_extractor_module, "litellm", FakeLiteLLM(payload))

    claims = await ClaimExtractor().extract(source, VerificationOptions())

    assert [claim.text for claim in claims] == [
        "PostgreSQL is an open-source relational database.",
        "PostgreSQL supports JSONB columns.",
    ]


@pytest.mark.asyncio
async def test_llm_failure_uses_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(claim_extractor_module, "litellm", FakeLiteLLM(fail=True))

    claims = await ClaimExtractor().extract(
        "The Eiffel Tower was built in 1889. It is located in Paris, France.",
        VerificationOptions(max_claims=10),
    )

    assert [claim.text for claim in claims] == [
        "The Eiffel Tower was built in 1889.",
        "The Eiffel Tower is located in Paris, France.",
    ]
    assert claims[1].source_sentence == "It is located in Paris, France."


@pytest.mark.asyncio
async def test_max_claims_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = [
        {
            "claim_text": f"Claim {index}.",
            "source_sentence": "Claim source sentence.",
            "position_hint": index,
        }
        for index in range(5)
    ]
    monkeypatch.setattr(claim_extractor_module, "litellm", FakeLiteLLM(payload))

    claims = await ClaimExtractor().extract(
        "Claim source sentence.",
        VerificationOptions(max_claims=2),
    )

    assert [claim.text for claim in claims] == ["Claim 0.", "Claim 1."]


def test_prompt_contains_examples_negative_example_and_json_contract() -> None:
    prompt = ClaimExtractor()._build_prompt("Ada Lovelace wrote notes.")
    prompt_text = "\n".join(message["content"] for message in prompt)

    assert prompt_text.count("Worked example") == 3
    assert "Negative example" in prompt_text
    assert "Return JSON only" in prompt_text
    assert "claim_text" in prompt_text
    assert "source_sentence" in prompt_text
    assert "position_hint" in prompt_text
