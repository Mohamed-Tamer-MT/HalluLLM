from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from api.schemas import VerificationOptions
from eval.benchmarks import BaseBenchmark
from eval.client import DirectPipelineVerifierClient
from eval.report import BenchmarkReport
from eval.runner import BenchmarkRunner, build_benchmark


@dataclass(frozen=True)
class AblationVariant:
    name: str
    description: str
    client_variant: str
    localize: bool


class AblationStudy:
    """Compare verifier system variants on the same benchmark slice."""

    variants: tuple[AblationVariant, ...] = (
        AblationVariant(
            name="A",
            description="NLI only (no claim decomposition)",
            client_variant="nli_only",
            localize=False,
        ),
        AblationVariant(
            name="B",
            description="Claim decomp + NLI (no span localization)",
            client_variant="decomp_nli",
            localize=False,
        ),
        AblationVariant(
            name="C",
            description="Full pipeline (claim decomp + NLI + span localization)",
            client_variant="full",
            localize=True,
        ),
        AblationVariant(
            name="D",
            description="Ensemble majority vote across 3 NLI models",
            client_variant="ensemble",
            localize=False,
        ),
    )

    async def run(
        self,
        benchmark: BaseBenchmark,
        n_samples: int = 500,
        output_dir: str | Path | None = None,
    ) -> list[BenchmarkReport]:
        reports: list[BenchmarkReport] = []
        for variant in self.variants:
            runner = BenchmarkRunner(
                client=DirectPipelineVerifierClient(variant=variant.client_variant),
                options=VerificationOptions(localize=variant.localize),
            )
            report = await runner.run(benchmark, n_samples=n_samples)
            report.benchmark_name = f"{benchmark.name}_variant_{variant.name}"
            reports.append(report)
            if output_dir is not None:
                report.save(Path(output_dir) / f"variant_{variant.name}")
        return reports


async def amain(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run verifier ablation study.")
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["halueval", "truthfulqa", "factscore", "ragas"],
    )
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("results/ablations"))
    args = parser.parse_args(argv)
    reports = await AblationStudy().run(
        build_benchmark(args.benchmark),
        n_samples=args.samples,
        output_dir=args.output,
    )
    for report in reports:
        print(report.to_markdown())
        print()
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(amain()))


if __name__ == "__main__":
    main()


__all__ = ["AblationStudy", "AblationVariant"]
