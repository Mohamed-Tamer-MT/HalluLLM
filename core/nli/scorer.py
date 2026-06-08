from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from config.settings import Settings, get_settings
from core.schemas import AtomicClaim, NLILabel, NLIResult
from monitoring.metrics import (
    FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL,
    FAITHFULNESS_VERIFIER_NLI_LATENCY_SECONDS,
)
from storage.redis_client import make_redis_client

NLI_INFERENCE_LATENCY_SECONDS = FAITHFULNESS_VERIFIER_NLI_LATENCY_SECONDS

_CACHE_TTL_SECONDS = 60 * 60 * 24
_DEFAULT_MODEL_ID = "microsoft/deberta-v3-large-mnli"
_LABEL_KEYS = ("entailment", "neutral", "contradiction")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class NLIScorer:
    """Score atomic claims against source documents with local MNLI inference."""

    def __init__(
        self,
        settings: Settings | None = None,
        redis_client: Any | None = None,
        model_id: str | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._redis = (
            redis_client if redis_client is not None else make_redis_client(self._settings)
        )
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
        self._pipeline: Any | None = None

    async def score_claims(
        self,
        claims: list[AtomicClaim],
        source_docs: list[str],
        batch_size: int = 16,
    ) -> list[NLIResult]:
        """Return NLI scores for claims, preserving input order."""
        if not claims:
            return []

        effective_batch_size = max(1, batch_size)
        started_at = time.perf_counter()
        premises = [self._build_premise(source_docs, claim) for claim in claims]
        results: list[NLIResult | None] = [None] * len(claims)
        missed_pairs: list[tuple[str, str]] = []
        missed_indexes: list[int] = []

        for index, (claim, premise) in enumerate(zip(claims, premises, strict=True)):
            cache_key = self._cache_key(premise, claim.text)
            cached = await self._cache_get(cache_key)
            if cached is not None:
                FAITHFULNESS_VERIFIER_CACHE_HITS_TOTAL.labels(stage="nli").inc()
                results[index] = cached
                continue

            missed_indexes.append(index)
            missed_pairs.append((premise, claim.text))

        if missed_pairs:
            infer_started_at = time.perf_counter()
            probabilities = await self._run_inference(missed_pairs, effective_batch_size)
            latency_seconds = time.perf_counter() - infer_started_at
            NLI_INFERENCE_LATENCY_SECONDS.observe(latency_seconds)

            latency_ms = latency_seconds * 1000.0 / len(missed_pairs)
            for missed_index, probs in zip(missed_indexes, probabilities, strict=True):
                claim = claims[missed_index]
                result = NLIResult(
                    claim_id=claim.claim_id,
                    entailment_prob=probs["entailment"],
                    neutral_prob=probs["neutral"],
                    contradiction_prob=probs["contradiction"],
                    label=NLILabel(self._map_label(probs)),
                    latency_ms=latency_ms,
                )
                results[missed_index] = result
                await self._cache_set(self._cache_key(premises[missed_index], claim.text), result)

        # Cache-only calls still have measurable scorer overhead for callers that surface it.
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        final_results: list[NLIResult] = []
        for result in results:
            if result is None:
                raise RuntimeError("NLI scorer failed to produce a result for every claim")
            final_results.append(
                result.model_copy(update={"latency_ms": result.latency_ms or elapsed_ms})
            )
        return final_results

    def _build_premise(self, source_docs: list[str], claim: AtomicClaim) -> str:
        """Retrieve the top-3 source sentences by BM25 and join them for NLI."""
        sentences = self._split_source_sentences(source_docs)
        if not sentences:
            return ""

        query_tokens = self._tokenize(claim.text)
        if not query_tokens:
            return " [SEP] ".join(sentences[:3])

        tokenized_sentences = [self._tokenize(sentence) for sentence in sentences]
        scores = self._bm25_scores(query_tokens, tokenized_sentences)
        ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))
        return " [SEP] ".join(sentences[index] for index, _ in ranked[:3])

    def _batch_infer(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Run local HF text-classification inference and normalize label probabilities."""
        batch_size = self._settings.nli_batch_size
        return self._batch_infer_with_batch_size(pairs, batch_size)

    def _map_label(self, probs: dict[str, float]) -> str:
        """Map thresholded probabilities to the public NLI label."""
        entailment = probs["entailment"]
        contradiction = probs["contradiction"]

        if (
            entailment >= self._settings.entailment_threshold
            and entailment >= contradiction
        ):
            return NLILabel.ENTAILED.value
        if contradiction >= self._settings.contradiction_threshold:
            return NLILabel.CONTRADICTED.value
        return NLILabel.NEUTRAL.value

    async def score(self, premise: str, hypothesis: str) -> NliScore:
        """Backward-compatible single-pair scoring API."""
        probabilities = await self._run_inference(
            [(premise, hypothesis)],
            self._settings.nli_batch_size,
        )
        probs = probabilities[0]
        return NliScore(
            entailment=probs["entailment"],
            neutral=probs["neutral"],
            contradiction=probs["contradiction"],
        )

    async def _run_inference(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
    ) -> list[dict[str, float]]:
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(
                None,
                partial(self._batch_infer_with_batch_size, pairs, batch_size),
            )
        except RuntimeError as exc:
            if batch_size == 1 or not self._is_gpu_oom(exc):
                raise
            self._empty_cuda_cache()
            return await loop.run_in_executor(
                None,
                partial(self._batch_infer_with_batch_size, pairs, 1),
            )

    def _batch_infer_with_batch_size(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
    ) -> list[dict[str, float]]:
        if not pairs:
            return []

        classifier = self._get_pipeline()
        normalized: list[dict[str, float]] = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            model_inputs = [
                {"text": premise, "text_pair": hypothesis}
                for premise, hypothesis in chunk
            ]
            outputs = classifier(
                model_inputs,
                batch_size=batch_size,
                truncation=True,
                max_length=self._settings.model_max_length,
                top_k=None,
            )
            normalized.extend(self._normalize_pipeline_outputs(outputs))
        return normalized

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                "text-classification",
                model=self._model_id,
                tokenizer=self._model_id,
                revision=self._settings.model_revision,
                device_map="auto",
            )
        return self._pipeline

    def _normalize_pipeline_outputs(self, outputs: Any) -> list[dict[str, float]]:
        if not isinstance(outputs, list):
            raise TypeError("NLI pipeline returned a non-list output")

        normalized: list[dict[str, float]] = []
        grouped_outputs = (
            [outputs]
            if outputs and all(isinstance(item, dict) for item in outputs)
            else outputs
        )

        for output in grouped_outputs:
            labels = output if isinstance(output, list) else [output]
            probabilities = self._empty_probabilities()
            for label_score in labels:
                if not isinstance(label_score, dict):
                    continue
                label = str(label_score.get("label", ""))
                score = float(label_score.get("score", 0.0))
                key = self._normalize_label(label)
                if key is not None:
                    probabilities[key] = score
            normalized.append(self._renormalize(probabilities))
        return normalized

    def _normalize_label(self, label: str) -> str | None:
        normalized = label.strip().lower().replace("-", "_")
        if "entail" in normalized:
            return "entailment"
        if "neutral" in normalized:
            return "neutral"
        if "contrad" in normalized:
            return "contradiction"

        label_map = {
            "label_0": "contradiction",
            "label_1": "neutral",
            "label_2": "entailment",
            "0": "contradiction",
            "1": "neutral",
            "2": "entailment",
        }
        return label_map.get(normalized)

    def _renormalize(self, probabilities: dict[str, float]) -> dict[str, float]:
        total = sum(probabilities.values())
        if total <= 0.0:
            return {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}
        return {key: probabilities[key] / total for key in _LABEL_KEYS}

    def _empty_probabilities(self) -> dict[str, float]:
        return {key: 0.0 for key in _LABEL_KEYS}

    def _split_source_sentences(self, source_docs: list[str]) -> list[str]:
        sentences: list[str] = []
        for document in source_docs:
            for sentence in _SENTENCE_RE.split(document.strip()):
                stripped = sentence.strip()
                if stripped:
                    sentences.append(stripped)
        return sentences

    def _bm25_scores(
        self,
        query_tokens: Sequence[str],
        tokenized_sentences: Sequence[Sequence[str]],
    ) -> list[float]:
        doc_count = len(tokenized_sentences)
        if doc_count == 0:
            return []

        avg_length = sum(len(tokens) for tokens in tokenized_sentences) / doc_count
        avg_length = max(avg_length, 1.0)
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized_sentences:
            document_frequency.update(set(tokens))

        query_counts = Counter(query_tokens)
        return [
            self._score_sentence_bm25(
                tokens,
                query_counts,
                document_frequency,
                doc_count,
                avg_length,
            )
            for tokens in tokenized_sentences
        ]

    def _score_sentence_bm25(
        self,
        sentence_tokens: Sequence[str],
        query_counts: Counter[str],
        document_frequency: Counter[str],
        doc_count: int,
        avg_length: float,
    ) -> float:
        if not sentence_tokens:
            return 0.0

        k1 = 1.5
        b = 0.75
        sentence_counts = Counter(sentence_tokens)
        score = 0.0
        sentence_length = len(sentence_tokens)
        for token, query_count in query_counts.items():
            term_frequency = sentence_counts[token]
            if term_frequency == 0:
                continue
            idf = math.log(
                (doc_count - document_frequency[token] + 0.5)
                / (document_frequency[token] + 0.5)
                + 1.0
            )
            denominator = term_frequency + k1 * (1.0 - b + b * sentence_length / avg_length)
            score += query_count * idf * (term_frequency * (k1 + 1.0)) / denominator
        return score

    def _tokenize(self, text: str) -> list[str]:
        return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]

    def _cache_key(self, premise: str, claim_text: str) -> str:
        digest = hashlib.sha256(f"{premise}\0{claim_text}".encode("utf-8")).hexdigest()
        return f"nli:{digest}"

    async def _cache_get(self, cache_key: str) -> NLIResult | None:
        try:
            cached = await self._redis.get(cache_key)
        except Exception:
            return None
        if not cached:
            return None
        try:
            return NLIResult.model_validate_json(cached)
        except ValueError:
            return None

    async def _cache_set(self, cache_key: str, result: NLIResult) -> None:
        try:
            await self._redis.setex(cache_key, _CACHE_TTL_SECONDS, result.model_dump_json())
        except Exception:
            return

    def _is_gpu_oom(self, exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return "out of memory" in message or "cuda oom" in message or "cublas" in message

    def _empty_cuda_cache(self) -> None:
        try:
            import torch
        except ImportError:
            return

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@dataclass(frozen=True)
class NliScore:
    entailment: float
    neutral: float
    contradiction: float


NliScorer = NLIScorer

__all__ = ["NLIScorer", "NliScorer", "NliScore", "NLI_INFERENCE_LATENCY_SECONDS"]
