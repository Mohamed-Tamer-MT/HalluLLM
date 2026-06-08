from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, cast
from uuid import UUID, uuid5

from api.schemas import VerificationOptions
from core.schemas import AtomicClaim


class _LiteLLMClient(Protocol):
    async def acompletion(self, **kwargs: Any) -> Any: ...


_litellm_module: Any | None
try:
    _litellm_module = importlib.import_module("litellm")
except ModuleNotFoundError:
    _litellm_module = None

litellm: _LiteLLMClient | None = cast(_LiteLLMClient | None, _litellm_module)


CLAIM_ID_NAMESPACE = UUID("0b4dd05f-61cf-4a57-9150-347cc958a1d9")
DEFAULT_MODEL = "gpt-4o-mini"

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_LEADING_PRONOUN_RE = re.compile(
    r"^(it|this|that|they|these|those|he|she)\b",
    flags=re.IGNORECASE,
)
_VERB_BOUNDARY_RE = re.compile(
    r"\b("
    r"is|are|was|were|has|have|had|stands|stand|stood|sits|sit|sat|"
    r"lies|lie|located|contains|contain|includes|include|uses|use|"
    r"won|wrote|created|founded|launched|published|built|opened|"
    r"discovered|developed|released"
    r")\b",
    flags=re.IGNORECASE,
)
_CONJUNCTION_SPLIT_RE = re.compile(
    r"\s+(?:and|but)\s+(?=("
    r"is|are|was|were|has|have|had|stands|stand|stood|sits|sit|sat|"
    r"lies|lie|located|contains|contain|includes|include|uses|use|"
    r"won|wrote|created|founded|launched|published|built|opened|"
    r"discovered|developed|released"
    r")\b)",
    flags=re.IGNORECASE,
)
_PARTICIPIAL_PHRASE_RE = re.compile(
    r"^(?P<subject>[A-Z][^,]{1,120}?),\s*(?P<phrase>(?:built|founded|created|"
    r"launched|published|released|opened|located|born|discovered|developed)\b[^,]+),"
    r"\s*(?P<rest>.+)$",
    flags=re.IGNORECASE,
)


class ClaimExtractor:
    """Extract minimal, independently verifiable claims from generated text."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("CLAIM_EXTRACTOR_MODEL", DEFAULT_MODEL)

    async def extract(self, text: str, options: VerificationOptions) -> list[AtomicClaim]:
        """Return atomic claims extracted from raw LLM output."""
        normalized_text = text.strip()
        if not normalized_text:
            return []

        try:
            if litellm is None:
                raise RuntimeError("litellm is not installed")

            completion = await litellm.acompletion(
                model=self.model,
                messages=self._build_prompt(normalized_text),
                temperature=0,
                response_format={"type": "json_object"},
            )
            claim_dicts = self._parse_llm_response(self._response_content(completion))
            if not claim_dicts:
                raise ValueError("claim extractor returned no parseable claims")
        except Exception:
            claim_dicts = self._fallback_claim_dicts(normalized_text)

        return self._to_atomic_claims(claim_dicts, options.max_claims)

    def _build_prompt(self, text: str) -> list[dict[str, str]]:
        """Build few-shot messages that constrain the extractor to JSON output."""
        system_prompt = (
            "You extract atomic factual claims from generated text for faithfulness "
            "verification. Each output claim must be decontextualized, atomic, and "
            "declarative. Resolve pronouns and elliptical references using the local "
            "sentence context. Do not add facts that are not stated. Split compound "
            "sentences into one independently verifiable proposition per claim. "
            "Return JSON only as an object with a top-level 'claims' array. Each claim "
            "object must contain exactly: claim_text, source_sentence, position_hint."
        )

        examples = (
            "Worked example 1\n"
            "Input: The Eiffel Tower, built in 1889, stands 330 metres tall and is "
            "located in Paris, France.\n"
            'Output: {"claims": ['
            '{"claim_text": "The Eiffel Tower was built in 1889.", '
            '"source_sentence": "The Eiffel Tower, built in 1889, stands 330 metres '
            'tall and is located in Paris, France.", "position_hint": 0}, '
            '{"claim_text": "The Eiffel Tower stands 330 metres tall.", '
            '"source_sentence": "The Eiffel Tower, built in 1889, stands 330 metres '
            'tall and is located in Paris, France.", "position_hint": 1}, '
            '{"claim_text": "The Eiffel Tower is located in Paris, France.", '
            '"source_sentence": "The Eiffel Tower, built in 1889, stands 330 metres '
            'tall and is located in Paris, France.", "position_hint": 2}'
            "]}\n\n"
            "Worked example 2\n"
            "Input: Marie Curie discovered polonium. She won the 1911 Nobel Prize in "
            "Chemistry.\n"
            'Output: {"claims": ['
            '{"claim_text": "Marie Curie discovered polonium.", '
            '"source_sentence": "Marie Curie discovered polonium.", "position_hint": 0}, '
            '{"claim_text": "Marie Curie won the 1911 Nobel Prize in Chemistry.", '
            '"source_sentence": "She won the 1911 Nobel Prize in Chemistry.", '
            '"position_hint": 1}'
            "]}\n\n"
            "Worked example 3\n"
            "Input: PostgreSQL is an open-source relational database, and it supports "
            "JSONB columns.\n"
            'Output: {"claims": ['
            '{"claim_text": "PostgreSQL is an open-source relational database.", '
            '"source_sentence": "PostgreSQL is an open-source relational database, and '
            'it supports JSONB columns.", "position_hint": 0}, '
            '{"claim_text": "PostgreSQL supports JSONB columns.", '
            '"source_sentence": "PostgreSQL is an open-source relational database, and '
            'it supports JSONB columns.", "position_hint": 1}'
            "]}\n\n"
            "Negative example\n"
            "Input: The company was founded in 2015 and it raised $10M.\n"
            "Do NOT output: The company was founded in 2015 and it raised $10M.\n"
            "Do NOT output: It raised $10M.\n"
            "Why: the first claim is compound, and the second depends on a pronoun. "
            "Output separate self-contained claims instead."
        )

        user_prompt = (
            "Extract atomic claims from this text. Return JSON only with claim_text, "
            "source_sentence, and position_hint for each claim.\n\n"
            f"Text:\n{text}"
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": examples},
            {"role": "user", "content": user_prompt},
        ]

    def _parse_llm_response(self, response: str) -> list[dict[str, Any]]:
        """Parse the model's JSON response into normalized claim dictionaries."""
        json_text = self._extract_json_text(response)
        if not json_text:
            return []

        try:
            payload = json.loads(json_text)
        except json.JSONDecodeError:
            return []

        if isinstance(payload, Mapping):
            raw_claims = payload.get("claims", [])
        else:
            raw_claims = payload

        if not isinstance(raw_claims, Sequence) or isinstance(raw_claims, str):
            return []

        claims: list[dict[str, Any]] = []
        for index, item in enumerate(raw_claims):
            if not isinstance(item, Mapping):
                continue

            claim_text = str(item.get("claim_text") or item.get("text") or "").strip()
            source_sentence = str(item.get("source_sentence") or "").strip()
            if not claim_text or not source_sentence:
                continue

            position_hint = item.get("position_hint", index)
            claims.append(
                {
                    "claim_text": self._ensure_terminal_punctuation(claim_text),
                    "source_sentence": self._ensure_terminal_punctuation(source_sentence),
                    "position_hint": position_hint,
                }
            )

        return claims

    def _fallback_claim_dicts(self, text: str) -> list[dict[str, Any]]:
        claims: list[dict[str, Any]] = []
        previous_subject: str | None = None

        for sentence in self._split_sentences(text):
            source_sentence = self._ensure_terminal_punctuation(sentence)
            working_sentence = source_sentence

            subject = self._infer_subject(working_sentence) or previous_subject
            if subject:
                previous_subject = subject
                working_sentence = self._replace_leading_pronoun(working_sentence, subject)

            extracted_sentences = self._split_compound_sentence(working_sentence, subject)
            for claim_text in extracted_sentences:
                claims.append(
                    {
                        "claim_text": self._ensure_terminal_punctuation(claim_text),
                        "source_sentence": source_sentence,
                        "position_hint": len(claims),
                    }
                )

        return claims

    def _to_atomic_claims(
        self,
        claim_dicts: Sequence[Mapping[str, Any]],
        max_claims: int,
    ) -> list[AtomicClaim]:
        atomic_claims: list[AtomicClaim] = []
        seen: set[tuple[str, str]] = set()

        for item in claim_dicts:
            claim_text = str(item.get("claim_text") or item.get("text") or "").strip()
            source_sentence = str(item.get("source_sentence") or "").strip()
            if not claim_text or not source_sentence:
                continue

            claim_text = self._ensure_terminal_punctuation(claim_text)
            source_sentence = self._ensure_terminal_punctuation(source_sentence)
            seen_key = (claim_text.casefold(), source_sentence.casefold())
            if seen_key in seen:
                continue
            seen.add(seen_key)

            position = len(atomic_claims)
            atomic_claims.append(
                AtomicClaim(
                    claim_id=uuid5(
                        CLAIM_ID_NAMESPACE,
                        f"{position}\0{source_sentence}\0{claim_text}",
                    ),
                    text=claim_text,
                    source_sentence=source_sentence,
                    position=position,
                )
            )
            if len(atomic_claims) >= max_claims:
                break

        return atomic_claims

    def _split_sentences(self, text: str) -> list[str]:
        return [part.strip() for part in _SENTENCE_RE.split(text.strip()) if part.strip()]

    def _split_compound_sentence(self, sentence: str, subject: str | None) -> list[str]:
        sentence_body = sentence.rstrip(".!?").strip()
        if not sentence_body:
            return []

        parts: list[str] = []
        match = _PARTICIPIAL_PHRASE_RE.match(sentence_body)
        if match:
            subject = match.group("subject").strip()
            phrase = match.group("phrase").strip()
            rest = match.group("rest").strip()
            parts.append(f"{subject} was {phrase}.")
            sentence_body = f"{subject} {rest}"

        split_parts = [
            part.strip(" ,;")
            for part in _CONJUNCTION_SPLIT_RE.split(sentence_body)
            if part and not _VERB_BOUNDARY_RE.fullmatch(part.strip())
        ]

        if len(split_parts) <= 1:
            return [*parts, sentence_body] if parts else [sentence_body]

        claims: list[str] = []
        for index, part in enumerate(split_parts):
            if index == 0 or not subject:
                claims.append(part)
                continue
            claims.append(f"{subject} {part}")

        parts.extend(claims)
        return parts

    def _infer_subject(self, sentence: str) -> str | None:
        sentence_body = sentence.rstrip(".!?").strip()
        if not sentence_body:
            return None

        comma_prefix = sentence_body.split(",", 1)[0].strip()
        if (
            comma_prefix
            and len(comma_prefix.split()) <= 8
            and not _VERB_BOUNDARY_RE.search(comma_prefix)
            and not _LEADING_PRONOUN_RE.fullmatch(comma_prefix)
        ):
            return comma_prefix

        match = _VERB_BOUNDARY_RE.search(sentence_body)
        if not match:
            return None

        subject = sentence_body[: match.start()].strip(" ,;")
        if not subject or _LEADING_PRONOUN_RE.fullmatch(subject):
            return None
        if len(subject.split()) > 10:
            return None
        return subject

    def _replace_leading_pronoun(self, sentence: str, subject: str) -> str:
        return _LEADING_PRONOUN_RE.sub(subject, sentence, count=1)

    def _extract_json_text(self, response: str) -> str | None:
        cleaned = response.strip()
        if not cleaned:
            return None

        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
        if fenced:
            cleaned = fenced.group(1).strip()

        if cleaned.startswith(("{", "[")) and cleaned.endswith(("}", "]")):
            return cleaned

        return self._find_first_json_document(cleaned)

    def _find_first_json_document(self, text: str) -> str | None:
        for start, char in enumerate(text):
            if char not in "[{":
                continue
            close_char = "]" if char == "[" else "}"
            depth = 0
            in_string = False
            escape = False
            for index in range(start, len(text)):
                current = text[index]
                if in_string:
                    if escape:
                        escape = False
                    elif current == "\\":
                        escape = True
                    elif current == '"':
                        in_string = False
                    continue
                if current == '"':
                    in_string = True
                elif current == char:
                    depth += 1
                elif current == close_char:
                    depth -= 1
                    if depth == 0:
                        return text[start : index + 1]
        return None

    def _response_content(self, completion: Any) -> str:
        if isinstance(completion, Mapping):
            choices = completion.get("choices", [])
        else:
            choices = getattr(completion, "choices", [])

        if not choices:
            return ""

        first_choice = choices[0]
        if isinstance(first_choice, Mapping):
            message = first_choice.get("message", {})
        else:
            message = getattr(first_choice, "message", {})

        if isinstance(message, Mapping):
            content = message.get("content", "")
        else:
            content = getattr(message, "content", "")

        return str(content or "")

    def _ensure_terminal_punctuation(self, text: str) -> str:
        stripped = " ".join(text.strip().split())
        if not stripped:
            return stripped
        if stripped[-1] in ".!?":
            return stripped
        return f"{stripped}."


async def _demo(text: str) -> None:
    extractor = ClaimExtractor()
    claims = await extractor.extract(text, VerificationOptions())
    print(json.dumps([claim.model_dump(mode="json") for claim in claims], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract atomic claims from generated text.")
    parser.add_argument("text", help="Raw LLM output to decompose into atomic claims.")
    args = parser.parse_args()
    asyncio.run(_demo(args.text))


if __name__ == "__main__":
    main()
