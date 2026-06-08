from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Span:
    """Character span annotation in the generated text."""

    start: int
    end: int
    text: str | None = None


@dataclass(frozen=True)
class BenchmarkSample:
    """Single faithfulness-verifier benchmark example."""

    sample_id: str
    benchmark: str
    task: str
    source_documents: list[str]
    llm_output: str
    is_hallucinated: bool
    hallucinated_spans: list[Span] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseBenchmark(Protocol):
    """Protocol implemented by all benchmark loaders."""

    name: str

    def iter_samples(self) -> Iterable[BenchmarkSample]:
        """Yield normalized benchmark samples."""


def take_samples(samples: Iterable[BenchmarkSample], n_samples: int | None) -> list[BenchmarkSample]:
    if n_samples is None or n_samples <= 0:
        return list(samples)
    return list(itertools.islice(samples, n_samples))


def iter_dataset_rows(
    dataset_name: str,
    config_name: str | None = None,
    split: str = "train",
    **kwargs: Any,
) -> Iterator[dict[str, Any]]:
    """Lazy HuggingFace dataset loader shared by benchmark adapters."""

    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Benchmark dataset loading requires the `datasets` package. "
            "Install project dependencies before running eval benchmarks."
        ) from exc

    dataset = (
        load_dataset(dataset_name, config_name, split=split, **kwargs)
        if config_name
        else load_dataset(dataset_name, split=split, **kwargs)
    )
    for row in dataset:
        if isinstance(row, dict):
            yield row


__all__ = ["BaseBenchmark", "BenchmarkSample", "Span", "iter_dataset_rows", "take_samples"]
