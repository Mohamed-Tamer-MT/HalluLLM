from __future__ import annotations

from uuid import uuid4

from api.schemas import (
    ClaimLabel,
    ClaimResult,
    HallucinatedSpan,
    HallucinationSeverity,
    VerificationResult,
    VerificationVerdict,
)
from eval.benchmarks.base import BenchmarkSample, Span
from eval.metrics import (
    PredictionRecord,
    auc_roc,
    compute_binary_metrics,
    compute_localization_f1,
    compute_reliability,
)


def _record(
    *,
    truth: bool,
    probability: float,
    predicted: bool,
    spans: list[Span] | None = None,
) -> PredictionRecord:
    sample = BenchmarkSample(
        sample_id=str(uuid4()),
        benchmark="fake",
        task="fake",
        source_documents=["source"],
        llm_output="Alpha beta gamma delta.",
        is_hallucinated=truth,
        hallucinated_spans=spans or [],
    )
    return PredictionRecord(
        sample=sample,
        result=VerificationResult(
            job_id=uuid4(),
            faithfulness_score=1.0 - probability,
            verdict=VerificationVerdict.HALLUCINATED if predicted else VerificationVerdict.FAITHFUL,
            claims=[],
            processing_ms=1.0,
            model_used="fake",
        ),
        hallucination_probability=probability,
        predicted_hallucinated=predicted,
        latency_ms=1.0,
    )


def test_binary_metrics_and_auc() -> None:
    records = [
        _record(truth=True, probability=0.9, predicted=True),
        _record(truth=False, probability=0.8, predicted=True),
        _record(truth=True, probability=0.7, predicted=True),
        _record(truth=False, probability=0.1, predicted=False),
    ]

    metrics = compute_binary_metrics(records)

    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 1.0
    assert round(metrics["f1"], 4) == 0.8
    assert auc_roc([True, False, True, False], [0.9, 0.8, 0.7, 0.1]) == 0.75


def test_reliability_bins_compute_ece() -> None:
    records = [
        _record(truth=True, probability=0.9, predicted=True),
        _record(truth=False, probability=0.1, predicted=False),
    ]

    ece, bins = compute_reliability(records, n_bins=2)

    assert round(ece, 4) == 0.1
    assert sum(bin.count for bin in bins) == 2


def test_localization_token_f1() -> None:
    record = _record(
        truth=True,
        probability=0.9,
        predicted=True,
        spans=[Span(start=6, end=16, text="beta gamma")],
    )
    record.result.claims.append(
        ClaimResult(
            claim_text="gamma delta",
            label=ClaimLabel.CONTRADICTED,
            confidence=0.9,
            evidence_span=None,
            hallucinated_span=HallucinatedSpan(
                char_start=11,
                char_end=22,
                text="gamma delta",
                severity=HallucinationSeverity.HIGH,
            ),
        )
    )

    assert compute_localization_f1([record]) == 0.5
