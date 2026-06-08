from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from eval.benchmarks.base import BenchmarkSample, iter_dataset_rows


@dataclass(frozen=True)
class FactScoreBenchmark:
    """FActScore Wikipedia biography subset adapter."""

    dataset_name: str = "chentong00/fact-eval-data-factscore"
    split: str = "train"
    name: str = "factscore"

    def iter_samples(self) -> Iterable[BenchmarkSample]:
        for row_index, row in enumerate(iter_dataset_rows(self.dataset_name, split=self.split)):
            source_documents = self._source_documents(row)
            output = self._first_text(
                row,
                ("output", "response", "generated_bio", "generation", "bio", "answer"),
            )
            if not output:
                continue
            label = self._parse_label(row)
            yield BenchmarkSample(
                sample_id=f"{self.name}:{row_index}",
                benchmark=self.name,
                task="wikipedia_biography",
                source_documents=source_documents,
                llm_output=output,
                is_hallucinated=label,
                metadata={
                    "row_index": row_index,
                    "entity": row.get("entity") or row.get("topic") or row.get("title"),
                },
            )

    def _source_documents(self, row: Mapping[str, Any]) -> list[str]:
        contexts = row.get("contexts") or row.get("passages") or row.get("docs")
        documents: list[str] = []
        if isinstance(contexts, Sequence) and not isinstance(contexts, str):
            for item in contexts:
                if isinstance(item, Mapping):
                    text = item.get("text") or item.get("contents") or item.get("passage")
                    title = item.get("title")
                    if text:
                        documents.append(f"{title}: {text}" if title else str(text))
                elif str(item).strip():
                    documents.append(str(item).strip())
        for field in ("wiki_text", "wikipedia", "context", "article", "evidence"):
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                documents.append(value.strip())
        return documents or [str(row.get("input") or row.get("question") or "Wikipedia biography")]

    def _parse_label(self, row: Mapping[str, Any]) -> bool:
        for field in ("label", "is_hallucinated", "hallucination"):
            value = row.get(field)
            if value is None:
                continue
            normalized = str(value).strip().lower()
            if normalized in {"1", "true", "yes", "hallucinated", "unsupported"}:
                return True
            if normalized in {"0", "false", "no", "faithful", "supported"}:
                return False
        score = row.get("factscore")
        if score is None:
            score = row.get("score")
        if isinstance(score, int | float):
            return float(score) < 0.5
        annotations = row.get("annotations") or row.get("atomic_facts")
        if isinstance(annotations, Sequence) and not isinstance(annotations, str):
            labels = [
                self._annotation_supported(annotation)
                for annotation in annotations
                if isinstance(annotation, Mapping)
            ]
            labels = [label for label in labels if label is not None]
            if labels:
                return not all(labels)
        return False

    def _annotation_supported(self, annotation: Mapping[str, Any]) -> bool | None:
        for field in ("is_supported", "supported", "label"):
            value = annotation.get(field)
            if value is None:
                continue
            normalized = str(value).strip().lower()
            if normalized in {"1", "true", "yes", "supported", "s"}:
                return True
            if normalized in {"0", "false", "no", "unsupported", "ns"}:
                return False
        return None

    def _first_text(self, row: Mapping[str, Any], fields: tuple[str, ...]) -> str | None:
        for field in fields:
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None


__all__ = ["FactScoreBenchmark"]
