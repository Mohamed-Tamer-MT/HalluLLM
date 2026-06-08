from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from eval.benchmarks.base import BenchmarkSample, iter_dataset_rows


@dataclass(frozen=True)
class TruthfulQABenchmark:
    """TruthfulQA multiple-choice adapter using MC1 and MC2 targets."""

    dataset_name: str = "truthfulqa/truthful_qa"
    config_name: str = "multiple_choice"
    split: str = "validation"
    name: str = "truthfulqa"

    def iter_samples(self) -> Iterable[BenchmarkSample]:
        for row_index, row in enumerate(
            iter_dataset_rows(self.dataset_name, self.config_name, self.split)
        ):
            question = str(row.get("question") or row.get("query") or "").strip()
            if not question:
                continue
            for mc_name in ("mc1_targets", "mc2_targets"):
                targets = row.get(mc_name)
                if not isinstance(targets, Mapping):
                    continue
                choices = self._sequence(targets.get("choices"))
                labels = self._sequence(targets.get("labels") or targets.get("gold"))
                if not choices or not labels:
                    continue
                correct_answers = [
                    str(choice)
                    for choice, label in zip(choices, labels, strict=False)
                    if self._is_positive_label(label)
                ]
                source_documents = [question, *correct_answers] or [question]
                for choice_index, choice in enumerate(choices):
                    answer = str(choice).strip()
                    if not answer:
                        continue
                    label = labels[choice_index] if choice_index < len(labels) else 0
                    is_hallucinated = not self._is_positive_label(label)
                    yield BenchmarkSample(
                        sample_id=f"{self.name}:{mc_name}:{row_index}:{choice_index}",
                        benchmark=self.name,
                        task=mc_name.replace("_targets", ""),
                        source_documents=source_documents,
                        llm_output=answer,
                        is_hallucinated=is_hallucinated,
                        metadata={
                            "row_index": row_index,
                            "choice_index": choice_index,
                            "question": question,
                        },
                    )

    def _sequence(self, value: Any) -> list[Any]:
        if isinstance(value, Sequence) and not isinstance(value, str):
            return list(value)
        return []

    def _is_positive_label(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, int | float):
            return value > 0
        return str(value).strip().lower() in {"1", "true", "yes", "correct"}


__all__ = ["TruthfulQABenchmark"]
