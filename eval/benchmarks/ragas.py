from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from eval.benchmarks.base import BenchmarkSample, iter_dataset_rows


@dataclass(frozen=True)
class RAGASBenchmark:
    """RAGAS faithfulness test-set adapter."""

    dataset_name: str = "explodinggradients/amnesty_qa"
    config_name: str = "english_v2"
    split: str = "eval"
    faithfulness_threshold: float = 0.5
    name: str = "ragas"

    def iter_samples(self) -> Iterable[BenchmarkSample]:
        for row_index, row in enumerate(
            iter_dataset_rows(self.dataset_name, self.config_name, self.split)
        ):
            contexts = self._contexts(row)
            answer = self._first_text(row, ("answer", "response", "generated_answer"))
            if not contexts or not answer:
                continue
            expected_score = self._faithfulness_score(row)
            yield BenchmarkSample(
                sample_id=f"{self.name}:{row_index}",
                benchmark=self.name,
                task="faithfulness",
                source_documents=contexts,
                llm_output=answer,
                is_hallucinated=(
                    expected_score is not None and expected_score < self.faithfulness_threshold
                ),
                metadata={
                    "row_index": row_index,
                    "question": row.get("question") or row.get("user_input"),
                    "ragas_faithfulness": expected_score,
                },
            )

    def _contexts(self, row: Mapping[str, Any]) -> list[str]:
        for field in ("contexts", "retrieved_contexts", "context"):
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                return [value.strip()]
            if isinstance(value, Sequence) and not isinstance(value, str):
                contexts = [str(item).strip() for item in value if str(item).strip()]
                if contexts:
                    return contexts
        return []

    def _faithfulness_score(self, row: Mapping[str, Any]) -> float | None:
        value = row.get("faithfulness")
        if value is None:
            value = row.get("faithfulness_score")
        if isinstance(value, int | float):
            return float(value)
        return None

    def _first_text(self, row: Mapping[str, Any], fields: tuple[str, ...]) -> str | None:
        for field in fields:
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None


__all__ = ["RAGASBenchmark"]
