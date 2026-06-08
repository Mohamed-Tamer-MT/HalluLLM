from __future__ import annotations

from collections.abc import Iterable
from uuid import uuid4

from api.schemas import VerificationOptions, VerificationResult, VerificationVerdict
from eval.benchmarks.base import BenchmarkSample
from eval.runner import BenchmarkRunner


class FakeBenchmark:
    name = "fake"

    def iter_samples(self) -> Iterable[BenchmarkSample]:
        yield BenchmarkSample(
            sample_id="faithful",
            benchmark=self.name,
            task="qa",
            source_documents=["Neil Armstrong walked on the Moon."],
            llm_output="Neil Armstrong walked on the Moon.",
            is_hallucinated=False,
        )
        yield BenchmarkSample(
            sample_id="hallucinated",
            benchmark=self.name,
            task="qa",
            source_documents=["Apollo 11 landed in 1969."],
            llm_output="Apollo 11 landed in 1972.",
            is_hallucinated=True,
        )


class FakeClient:
    async def verify(
        self,
        sample: BenchmarkSample,
        *,
        batch_size: int = 1,
        options: VerificationOptions | None = None,
    ) -> VerificationResult:
        del batch_size, options
        is_hallucinated = sample.sample_id == "hallucinated"
        return VerificationResult(
            job_id=uuid4(),
            faithfulness_score=0.1 if is_hallucinated else 0.95,
            verdict=VerificationVerdict.HALLUCINATED
            if is_hallucinated
            else VerificationVerdict.FAITHFUL,
            claims=[],
            processing_ms=1.0,
            model_used="fake",
        )


async def test_runner_computes_report() -> None:
    runner = BenchmarkRunner(
        client=FakeClient(),
        throughput_batch_sizes=(1,),
    )

    report = await runner.run(FakeBenchmark(), n_samples=2)

    assert report.n_samples == 2
    assert report.metrics["f1"] == 1.0
    assert len(report.predictions) == 2
