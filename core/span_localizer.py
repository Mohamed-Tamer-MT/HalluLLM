from __future__ import annotations

import asyncio
import os
import re
from difflib import SequenceMatcher
from functools import partial
from typing import Any

from api.schemas import HallucinatedSpan, HallucinationSeverity
from config.settings import Settings, get_settings
from core.schemas import AtomicClaim, NLILabel, NLIResult

_DEFAULT_MODEL_ID = "microsoft/deberta-v3-large-mnli"
_TOKEN_RE = re.compile(r"\S+")


class SpanLocalizer:
    """Map unsupported or contradicted atomic claims back to LLM-output spans."""

    def __init__(
        self,
        settings: Settings | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
        model_id: str | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        settings_model_id = getattr(self._settings, "model_id", None)
        settings_model_name = getattr(self._settings, "model_name", None)
        self._model_id = (
            model_id
            or os.getenv("MODEL_ID")
            or os.getenv("NLI_MODEL_ID")
            or settings_model_id
            or settings_model_name
            or _DEFAULT_MODEL_ID
        )
        self._model = model
        self._tokenizer = tokenizer
        self._severity_contradiction_prob = 0.0

    async def localize(
        self,
        nli_results: list[NLIResult],
        claims: list[AtomicClaim],
        original_output: str,
    ) -> list[HallucinatedSpan]:
        claims_by_id = {claim.claim_id: claim for claim in claims}
        spans: list[HallucinatedSpan] = []

        for nli_result in nli_results:
            claim = claims_by_id.get(nli_result.claim_id)
            if claim is None or not self._should_localize(nli_result):
                continue

            attribution_scores = await self._compute_attribution_async(nli_result, claim)
            char_start, char_end = self._align_to_output(claim, original_output)
            if char_end <= char_start:
                continue

            self._severity_contradiction_prob = nli_result.contradiction_prob
            severity = self._severity(attribution_scores, str(nli_result.label))
            spans.append(
                HallucinatedSpan(
                    char_start=char_start,
                    char_end=char_end,
                    text=original_output[char_start:char_end],
                    severity=HallucinationSeverity(severity),
                )
            )

        return spans

    def _align_to_output(self, claim: AtomicClaim, output: str) -> tuple[int, int]:
        claim_start = self._find_text(output, claim.text)
        if claim_start is not None:
            return claim_start, claim_start + len(claim.text)

        source_start = self._find_text(output, claim.source_sentence)
        if source_start is not None:
            relative_start, relative_end = self._align_claim_to_source_sentence(claim)
            if relative_end <= relative_start:
                return source_start, source_start + len(claim.source_sentence)
            absolute_start = source_start + relative_start
            absolute_end = source_start + relative_end
            return self._trim_span(output, absolute_start, absolute_end)

        return self._best_effort_output_match(claim.text, output)

    def _compute_attribution(self, nli_result: NLIResult, claim: AtomicClaim) -> list[float]:
        """Return normalized integrated-gradient scores for hypothesis tokens."""
        try:
            return self._compute_integrated_gradients(nli_result, claim)
        except Exception:
            return self._fallback_attribution(claim.text)

    def _severity(self, attribution_scores: list[float], label: str) -> str:
        if label != NLILabel.CONTRADICTED.value:
            return HallucinationSeverity.LOW.value

        contradiction_prob = self._severity_contradiction_prob
        if contradiction_prob > 0.85:
            return HallucinationSeverity.HIGH.value
        if contradiction_prob > 0.65:
            return HallucinationSeverity.MED.value
        return HallucinationSeverity.LOW.value

    async def _compute_attribution_async(
        self,
        nli_result: NLIResult,
        claim: AtomicClaim,
    ) -> list[float]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            partial(self._compute_attribution, nli_result, claim),
        )

    def _should_localize(self, nli_result: NLIResult) -> bool:
        if nli_result.label == NLILabel.CONTRADICTED:
            return True
        return (
            nli_result.label == NLILabel.NEUTRAL
            and nli_result.neutral_prob > self._settings.neutral_threshold
        )

    def _compute_integrated_gradients(
        self,
        nli_result: NLIResult,
        claim: AtomicClaim,
    ) -> list[float]:
        del nli_result

        import torch
        from captum.attr import LayerIntegratedGradients

        model, tokenizer = self._load_model_and_tokenizer()
        model.eval()

        encoded = tokenizer(
            claim.source_sentence,
            claim.text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=self._settings.model_max_length,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        sequence_ids = encoded.sequence_ids(0)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        token_type_ids = encoded.get("token_type_ids")
        baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id or 0)
        contradiction_index = self._contradiction_label_index(model)

        def forward_with_token_types(
            ids: Any,
            mask: Any,
            types: Any,
        ) -> Any:
            outputs = model(
                input_ids=ids.long(),
                attention_mask=mask,
                token_type_ids=types,
            )
            return outputs.logits[:, contradiction_index]

        def forward_without_token_types(ids: Any, mask: Any) -> Any:
            outputs = model(input_ids=ids.long(), attention_mask=mask)
            return outputs.logits[:, contradiction_index]

        if token_type_ids is None:
            forward_func = forward_without_token_types
            additional_args = (attention_mask,)
        else:
            forward_func = forward_with_token_types
            additional_args = (attention_mask, token_type_ids)

        integrated_gradients = LayerIntegratedGradients(
            forward_func,
            model.get_input_embeddings(),
        )
        attributions = integrated_gradients.attribute(
            inputs=input_ids,
            baselines=baseline_ids,
            additional_forward_args=additional_args,
            n_steps=16,
        )
        token_scores = attributions.sum(dim=-1).squeeze(0).abs().detach().cpu().tolist()
        hypothesis_scores = [
            float(score)
            for score, sequence_id, offset in zip(token_scores, sequence_ids, offsets, strict=True)
            if sequence_id == 1 and offset[1] > offset[0]
        ]
        return self._normalize_scores(hypothesis_scores)

    def _load_model_and_tokenizer(self) -> tuple[Any, Any]:
        if self._model is None or self._tokenizer is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_id,
                revision=self._settings.model_revision,
                use_fast=True,
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self._model_id,
                revision=self._settings.model_revision,
                device_map="auto",
            )
        return self._model, self._tokenizer

    def _contradiction_label_index(self, model: Any) -> int:
        id_to_label = getattr(model.config, "id2label", {})
        for label_id, label in id_to_label.items():
            if "contrad" in str(label).lower():
                return int(label_id)
        return 0

    def _fallback_attribution(self, claim_text: str) -> list[float]:
        token_count = len(list(_TOKEN_RE.finditer(claim_text)))
        if token_count == 0:
            return []
        score = 1.0 / token_count
        return [score for _ in range(token_count)]

    def _normalize_scores(self, scores: list[float]) -> list[float]:
        total = sum(scores)
        if total <= 0.0:
            return [1.0 / len(scores) for _ in scores] if scores else []
        return [score / total for score in scores]

    def _align_claim_to_source_sentence(self, claim: AtomicClaim) -> tuple[int, int]:
        matcher = SequenceMatcher(
            None,
            claim.text.lower(),
            claim.source_sentence.lower(),
            autojunk=False,
        )
        blocks = [
            block
            for block in matcher.get_matching_blocks()
            if block.size >= 3
            and claim.source_sentence[block.b : block.b + block.size].strip()
        ]
        if not blocks:
            return 0, len(claim.source_sentence)

        start = min(block.b for block in blocks)
        end = max(block.b + block.size for block in blocks)
        return start, end

    def _best_effort_output_match(self, claim_text: str, output: str) -> tuple[int, int]:
        matcher = SequenceMatcher(None, claim_text.lower(), output.lower(), autojunk=False)
        match = matcher.find_longest_match(0, len(claim_text), 0, len(output))
        if match.size <= 0:
            return 0, min(len(output), len(claim_text))
        return self._trim_span(output, match.b, match.b + match.size)

    def _find_text(self, haystack: str, needle: str) -> int | None:
        if not needle:
            return None
        direct_index = haystack.find(needle)
        if direct_index >= 0:
            return direct_index

        lower_index = haystack.lower().find(needle.lower())
        return lower_index if lower_index >= 0 else None

    def _trim_span(self, text: str, start: int, end: int) -> tuple[int, int]:
        bounded_start = max(0, min(start, len(text)))
        bounded_end = max(bounded_start, min(end, len(text)))

        while bounded_start < bounded_end and text[bounded_start].isspace():
            bounded_start += 1
        while bounded_end > bounded_start and text[bounded_end - 1].isspace():
            bounded_end -= 1

        while bounded_start > 0 and text[bounded_start - 1].isalnum():
            bounded_start -= 1
        while bounded_end < len(text) and text[bounded_end].isalnum():
            bounded_end += 1

        return bounded_start, bounded_end


def highlight_hallucinated_spans(output: str, verification_result: Any) -> str:
    """Return output with hallucinated spans highlighted using ANSI color codes."""
    ansi_start = "\033[41;97m"
    ansi_end = "\033[0m"
    spans: list[HallucinatedSpan] = []
    for claim_result in getattr(verification_result, "claims", []):
        span = getattr(claim_result, "hallucinated_span", None)
        if span is not None:
            spans.append(span)

    highlighted = output
    for span in sorted(spans, key=lambda item: item.char_start, reverse=True):
        highlighted = (
            highlighted[: span.char_start]
            + ansi_start
            + highlighted[span.char_start : span.char_end]
            + ansi_end
            + highlighted[span.char_end :]
        )
    return highlighted


def print_highlighted_hallucinations(output: str, verification_result: Any) -> None:
    print(highlight_hallucinated_spans(output, verification_result))


__all__ = [
    "SpanLocalizer",
    "highlight_hallucinated_spans",
    "print_highlighted_hallucinations",
]
