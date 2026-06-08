from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

import httpx

from api.schemas import (
    ClaimLabel,
    ClaimResult,
    HallucinatedSpan,
    VerificationOptions,
    VerificationRequest,
    VerificationResult,
    VerificationVerdict,
)
from core.claim_extractor import ClaimExtractor
from core.nli_scorer import NLIScorer
from core.schemas import AtomicClaim, NLILabel, NLIResult
from core.span_localizer import SpanLocalizer
from eval.benchmarks.base import BenchmarkSample


class VerifierClient(Protocol):
    async def verify(
        self,
        sample: BenchmarkSample,
        *,
        batch_size: int = 1,
        options: VerificationOptions | None = None,
    ) -> VerificationResult:
        """Run one sample through the verifier."""


@dataclass
class HTTPVerifierClient:
    """Client for the asynchronous faithfulness-verifier HTTP API."""

    base_url: str
    api_key: str | None = None
    timeout_seconds: float = 300.0
    poll_interval_seconds: float = 1.0

    async def verify(
        self,
        sample: BenchmarkSample,
        *,
        batch_size: int = 1,
        options: VerificationOptions | None = None,
    ) -> VerificationResult:
        del batch_size
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        request = VerificationRequest(
            source_documents=sample.source_documents,
            llm_output=sample.llm_output,
            options=options or VerificationOptions(),
        )
        async with httpx.AsyncClient(
            base_url=self.base_url.rstrip("/"),
            headers=headers,
            timeout=self.timeout_seconds,
        ) as client:
            response = await client.post("/v1/verify", json=request.model_dump(mode="json"))
            response.raise_for_status()
            job_id = response.json()["job_id"]
            deadline = time.monotonic() + self.timeout_seconds
            while time.monotonic() < deadline:
                result_response = await client.get(f"/v1/jobs/{job_id}/result")
                if result_response.status_code == 200:
                    return VerificationResult.model_validate(result_response.json())
                if result_response.status_code not in {202, 409}:
                    result_response.raise_for_status()
                await asyncio.sleep(self.poll_interval_seconds)
        raise TimeoutError(f"verification job timed out for sample {sample.sample_id}")


@dataclass
class DirectPipelineVerifierClient:
    """Local in-process verifier used for development and CI smoke tests."""

    variant: str = "full"
    ensemble_model_ids: tuple[str, ...] = (
        "microsoft/deberta-v3-large-mnli",
        "roberta-large-mnli",
        "facebook/bart-large-mnli",
    )

    async def verify(
        self,
        sample: BenchmarkSample,
        *,
        batch_size: int = 1,
        options: VerificationOptions | None = None,
    ) -> VerificationResult:
        resolved_options = options or VerificationOptions()
        started_at = time.perf_counter()
        if self.variant == "nli_only":
            claims = [self._single_claim(sample.llm_output)]
        else:
            claims = await ClaimExtractor().extract(sample.llm_output, resolved_options)

        if self.variant == "ensemble":
            nli_results = await self._score_ensemble(claims, sample.source_documents, batch_size)
        else:
            nli_results = await NLIScorer(model_id=resolved_options.model_id).score_claims(
                claims,
                sample.source_documents,
                batch_size=batch_size,
            )

        localize = resolved_options.localize and self.variant == "full"
        spans = (
            await SpanLocalizer(model_id=resolved_options.model_id).localize(
                nli_results,
                claims,
                sample.llm_output,
            )
            if localize
            else []
        )
        span_by_claim_id = self._map_spans_to_claims(nli_results, spans)
        claim_results = [
            ClaimResult(
                claim_text=claim.text,
                label=ClaimLabel(result.label.value),
                confidence=max(
                    result.entailment_prob,
                    result.neutral_prob,
                    result.contradiction_prob,
                ),
                evidence_span=None,
                hallucinated_span=span_by_claim_id.get(str(claim.claim_id)),
            )
            for claim, result in zip(claims, nli_results, strict=True)
        ]
        return VerificationResult(
            job_id=uuid4(),
            faithfulness_score=self._faithfulness_score(nli_results),
            verdict=self._verdict(nli_results),
            claims=claim_results,
            processing_ms=(time.perf_counter() - started_at) * 1000.0,
            model_used=self._model_used(resolved_options),
        )

    def _single_claim(self, text: str) -> AtomicClaim:
        return AtomicClaim(
            claim_id=uuid4(),
            text=text,
            source_sentence=text,
            position=0,
        )

    async def _score_ensemble(
        self,
        claims: list[AtomicClaim],
        source_documents: list[str],
        batch_size: int,
    ) -> list[NLIResult]:
        model_results = [
            await NLIScorer(model_id=model_id).score_claims(
                claims,
                source_documents,
                batch_size=batch_size,
            )
            for model_id in self.ensemble_model_ids
        ]
        ensembled: list[NLIResult] = []
        for claim_index, claim in enumerate(claims):
            per_model = [results[claim_index] for results in model_results]
            label = Counter(result.label for result in per_model).most_common(1)[0][0]
            probabilities = self._ensemble_probabilities(per_model, label)
            ensembled.append(
                NLIResult(
                    claim_id=claim.claim_id,
                    entailment_prob=probabilities[NLILabel.ENTAILED],
                    neutral_prob=probabilities[NLILabel.NEUTRAL],
                    contradiction_prob=probabilities[NLILabel.CONTRADICTED],
                    label=label,
                    latency_ms=sum(r.latency_ms for r in per_model),
                )
            )
        return ensembled

    def _ensemble_probabilities(
        self,
        per_model: list[NLIResult],
        voted_label: NLILabel,
    ) -> dict[NLILabel, float]:
        probabilities = {
            NLILabel.ENTAILED: sum(r.entailment_prob for r in per_model) / len(per_model),
            NLILabel.NEUTRAL: sum(r.neutral_prob for r in per_model) / len(per_model),
            NLILabel.CONTRADICTED: sum(r.contradiction_prob for r in per_model) / len(per_model),
        }
        if voted_label != NLILabel.NEUTRAL and probabilities[voted_label] < max(
            probabilities.values()
        ):
            max_label = max(probabilities, key=lambda key: probabilities[key])
            probabilities[voted_label], probabilities[max_label] = (
                probabilities[max_label],
                probabilities[voted_label],
            )
        return probabilities

    def _map_spans_to_claims(
        self,
        nli_results: list[NLIResult],
        spans: list[HallucinatedSpan],
    ) -> dict[str, HallucinatedSpan]:
        unsupported = [
            result
            for result in nli_results
            if result.label in {NLILabel.CONTRADICTED, NLILabel.NEUTRAL}
        ]
        return {
            str(result.claim_id): span
            for result, span in zip(unsupported, spans, strict=False)
        }

    def _faithfulness_score(self, nli_results: list[NLIResult]) -> float:
        if not nli_results:
            return 1.0
        return sum(result.entailment_prob for result in nli_results) / len(nli_results)

    def _verdict(self, nli_results: list[NLIResult]) -> VerificationVerdict:
        if any(result.label == NLILabel.CONTRADICTED for result in nli_results):
            return VerificationVerdict.HALLUCINATED
        if any(result.label == NLILabel.NEUTRAL for result in nli_results):
            return VerificationVerdict.UNCERTAIN
        return VerificationVerdict.FAITHFUL

    def _model_used(self, options: VerificationOptions) -> str:
        if self.variant == "ensemble":
            return "ensemble:" + ",".join(self.ensemble_model_ids)
        return options.model_id


__all__ = ["DirectPipelineVerifierClient", "HTTPVerifierClient", "VerifierClient"]
