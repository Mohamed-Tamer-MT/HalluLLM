from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from api.schemas import VerificationResult, VerificationVerdict
from eval.benchmarks.base import BenchmarkSample, Span

TOKEN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class ReliabilityBin:
    index: int
    lower: float
    upper: float
    count: int
    mean_probability: float
    observed_rate: float


@dataclass(frozen=True)
class PredictionRecord:
    sample: BenchmarkSample
    result: VerificationResult
    hallucination_probability: float
    predicted_hallucinated: bool
    latency_ms: float
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample.sample_id,
            "benchmark": self.sample.benchmark,
            "task": self.sample.task,
            "source_documents": self.sample.source_documents,
            "llm_output": self.sample.llm_output,
            "ground_truth_hallucinated": self.sample.is_hallucinated,
            "ground_truth_spans": [
                {"char_start": span.start, "char_end": span.end, "text": span.text}
                for span in self.sample.hallucinated_spans
            ],
            "hallucination_probability": self.hallucination_probability,
            "predicted_hallucinated": self.predicted_hallucinated,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "result": self.result.model_dump(mode="json"),
            "metadata": self.sample.metadata,
        }


def compute_binary_metrics(records: list[PredictionRecord]) -> dict[str, float]:
    if not records:
        return _empty_metrics()
    y_true = [record.sample.is_hallucinated for record in records]
    y_pred = [record.predicted_hallucinated for record in records]
    scores = [record.hallucination_probability for record in records]
    tp = sum(true and pred for true, pred in zip(y_true, y_pred, strict=True))
    tn = sum(not true and not pred for true, pred in zip(y_true, y_pred, strict=True))
    fp = sum(not true and pred for true, pred in zip(y_true, y_pred, strict=True))
    fn = sum(true and not pred for true, pred in zip(y_true, y_pred, strict=True))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "accuracy": _safe_div(tp + tn, len(records)),
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "auc_roc": auc_roc(y_true, scores),
        "true_positive": float(tp),
        "true_negative": float(tn),
        "false_positive": float(fp),
        "false_negative": float(fn),
    }


def compute_reliability(
    records: list[PredictionRecord],
    n_bins: int = 10,
) -> tuple[float, list[ReliabilityBin]]:
    if not records:
        return 0.0, []
    bins: list[ReliabilityBin] = []
    ece = 0.0
    total_count = len(records)
    for index in range(n_bins):
        lower = index / n_bins
        upper = (index + 1) / n_bins
        selected = [
            record
            for record in records
            if lower <= record.hallucination_probability < upper
            or (index == n_bins - 1 and record.hallucination_probability == 1.0)
        ]
        if not selected:
            bins.append(ReliabilityBin(index, lower, upper, 0, 0.0, 0.0))
            continue
        mean_probability = sum(record.hallucination_probability for record in selected) / len(
            selected
        )
        observed_rate = sum(record.sample.is_hallucinated for record in selected) / len(selected)
        ece += (len(selected) / total_count) * abs(mean_probability - observed_rate)
        bins.append(
            ReliabilityBin(
                index=index,
                lower=lower,
                upper=upper,
                count=len(selected),
                mean_probability=mean_probability,
                observed_rate=observed_rate,
            )
        )
    return ece, bins


def compute_localization_f1(records: list[PredictionRecord]) -> float | None:
    span_records = [record for record in records if record.sample.hallucinated_spans]
    if not span_records:
        return None
    tp = fp = fn = 0
    for record in span_records:
        truth_tokens = _tokens_covered(record.sample.llm_output, record.sample.hallucinated_spans)
        predicted_spans = [
            Span(
                start=claim.hallucinated_span.char_start,
                end=claim.hallucinated_span.char_end,
                text=claim.hallucinated_span.text,
            )
            for claim in record.result.claims
            if claim.hallucinated_span is not None
        ]
        predicted_tokens = _tokens_covered(record.sample.llm_output, predicted_spans)
        tp += len(truth_tokens & predicted_tokens)
        fp += len(predicted_tokens - truth_tokens)
        fn += len(truth_tokens - predicted_tokens)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return _safe_div(2 * precision * recall, precision + recall)


def hallucination_probability(result: VerificationResult) -> float:
    if result.verdict == VerificationVerdict.HALLUCINATED:
        claim_probs = [
            claim.confidence
            for claim in result.claims
            if claim.label in {"CONTRADICTED", "NEUTRAL"}
        ]
        return max([1.0 - result.faithfulness_score, *claim_probs], default=1.0)
    return max(0.0, min(1.0, 1.0 - result.faithfulness_score))


def latency_percentiles(records: list[PredictionRecord]) -> dict[str, float]:
    values = sorted(record.latency_ms for record in records)
    return {
        "latency_p50_ms": percentile(values, 50),
        "latency_p95_ms": percentile(values, 95),
        "latency_p99_ms": percentile(values, 99),
    }


def percentile(values: list[float], percent: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    rank = (percent / 100.0) * (len(values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return values[lower]
    weight = rank - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def auc_roc(y_true: list[bool], scores: list[float]) -> float:
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return 0.0
    sorted_pairs = sorted(zip(scores, y_true, strict=True), key=lambda item: item[0])
    rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(sorted_pairs):
        tie_end = index
        while tie_end < len(sorted_pairs) and sorted_pairs[tie_end][0] == sorted_pairs[index][0]:
            tie_end += 1
        avg_rank = (rank + tie_end) / 2.0
        rank_sum += sum(avg_rank for _score, label in sorted_pairs[index:tie_end] if label)
        rank = tie_end + 1
        index = tie_end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _tokens_covered(text: str, spans: list[Span]) -> set[int]:
    token_offsets = [(match.start(), match.end()) for match in TOKEN_RE.finditer(text)]
    covered: set[int] = set()
    for token_index, (token_start, token_end) in enumerate(token_offsets):
        if any(span.start < token_end and span.end > token_start for span in spans):
            covered.add(token_index)
    return covered


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _empty_metrics() -> dict[str, float]:
    return {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "auc_roc": 0.0,
        "true_positive": 0.0,
        "true_negative": 0.0,
        "false_positive": 0.0,
        "false_negative": 0.0,
    }


__all__ = [
    "PredictionRecord",
    "ReliabilityBin",
    "compute_binary_metrics",
    "compute_localization_f1",
    "compute_reliability",
    "hallucination_probability",
    "latency_percentiles",
]
