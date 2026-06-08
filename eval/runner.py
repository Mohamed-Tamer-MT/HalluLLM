from __future__ import annotations

import argparse
import asyncio
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from api.schemas import VerificationOptions
from eval.benchmarks import (
    BaseBenchmark,
    FactScoreBenchmark,
    HaluEvalBenchmark,
    RAGASBenchmark,
    TruthfulQABenchmark,
)
from eval.benchmarks.base import BenchmarkSample, take_samples
from eval.client import DirectPipelineVerifierClient, HTTPVerifierClient, VerifierClient
from eval.metrics import (
    PredictionRecord,
    compute_binary_metrics,
    compute_localization_f1,
    compute_reliability,
    hallucination_probability,
    latency_percentiles,
)
from eval.report import BenchmarkReport


@dataclass
class BenchmarkRunner:
    client: VerifierClient
    threshold: float = 0.5
    throughput_batch_sizes: tuple[int, ...] = (1, 8, 32)
    throughput_sample_limit: int | None = None
    options: VerificationOptions = field(default_factory=VerificationOptions)

    async def run(self, benchmark: BaseBenchmark, n_samples: int = 500) -> BenchmarkReport:
        samples = take_samples(benchmark.iter_samples(), n_samples)
        records, duration_seconds = await self._run_samples(samples, batch_size=1)
        throughput = {"throughput_bs1": self._samples_per_second(len(samples), duration_seconds)}
        for batch_size in self.throughput_batch_sizes:
            if batch_size == 1:
                continue
            throughput_samples = (
                samples[: self.throughput_sample_limit]
                if self.throughput_sample_limit is not None
                else samples
            )
            _, duration = await self._run_samples(throughput_samples, batch_size=batch_size)
            throughput[f"throughput_bs{batch_size}"] = self._samples_per_second(
                len(throughput_samples),
                duration,
            )

        binary_metrics = compute_binary_metrics(records)
        ece, reliability_bins = compute_reliability(records)
        localization_f1 = compute_localization_f1(records)
        metrics = {
            **binary_metrics,
            **latency_percentiles(records),
            **throughput,
            "ece": ece,
            "localization_token_f1": localization_f1 if localization_f1 is not None else 0.0,
        }
        return BenchmarkReport(
            benchmark_name=benchmark.name,
            n_samples=len(samples),
            metrics=metrics,
            predictions=records,
            reliability_bins=reliability_bins,
            throughput=throughput,
        )

    async def _run_samples(
        self,
        samples: Sequence[BenchmarkSample],
        batch_size: int,
    ) -> tuple[list[PredictionRecord], float]:
        started_at = time.perf_counter()
        records: list[PredictionRecord] = []
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            chunk_records = await asyncio.gather(
                *(self._run_one(sample, batch_size=batch_size) for sample in chunk)
            )
            records.extend(chunk_records)
        return records, time.perf_counter() - started_at

    async def _run_one(self, sample: BenchmarkSample, batch_size: int) -> PredictionRecord:
        started_at = time.perf_counter()
        result = await self.client.verify(sample, batch_size=batch_size, options=self.options)
        latency_ms = (time.perf_counter() - started_at) * 1000.0
        probability = hallucination_probability(result)
        return PredictionRecord(
            sample=sample,
            result=result,
            hallucination_probability=probability,
            predicted_hallucinated=probability >= self.threshold,
            latency_ms=latency_ms,
        )

    def _samples_per_second(self, count: int, duration_seconds: float) -> float:
        return count / duration_seconds if duration_seconds > 0 else 0.0


def build_benchmark(name: str) -> BaseBenchmark:
    normalized = name.strip().lower()
    if normalized == "halueval":
        return HaluEvalBenchmark()
    if normalized == "truthfulqa":
        return TruthfulQABenchmark()
    if normalized == "factscore":
        return FactScoreBenchmark()
    if normalized == "ragas":
        return RAGASBenchmark()
    raise ValueError(f"unknown benchmark: {name}")


def build_client(api_url: str | None, api_key: str | None, variant: str) -> VerifierClient:
    resolved_api_url = api_url or os.getenv("FAITHFULNESS_API_URL")
    resolved_api_key = api_key or os.getenv("FAITHFULNESS_API_KEY")
    if resolved_api_url:
        return HTTPVerifierClient(base_url=resolved_api_url, api_key=resolved_api_key)
    return DirectPipelineVerifierClient(variant=variant)


async def amain(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run faithfulness-verifier benchmarks.")
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["halueval", "truthfulqa", "factscore", "ragas"],
    )
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--api-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model-id", default=None)
    parser.add_argument(
        "--variant",
        choices=["full", "nli_only", "decomp_nli", "ensemble"],
        default="full",
    )
    parser.add_argument("--throughput-samples", type=int, default=None)
    args = parser.parse_args(argv)

    options = VerificationOptions(
        model_id=args.model_id or VerificationOptions().model_id,
        localize=args.variant == "full",
    )
    runner = BenchmarkRunner(
        client=build_client(args.api_url, args.api_key, args.variant),
        threshold=args.threshold,
        throughput_sample_limit=args.throughput_samples,
        options=options,
    )
    report = await runner.run(build_benchmark(args.benchmark), n_samples=args.samples)
    paths = report.save(args.output)
    print(report.to_markdown())
    print(f"\nSaved report: {paths['markdown']}")
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(amain()))


if __name__ == "__main__":
    main()


__all__ = ["BenchmarkRunner", "build_benchmark", "build_client"]
