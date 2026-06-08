from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from eval.benchmarks.base import BenchmarkSample, Span, iter_dataset_rows


@dataclass(frozen=True)
class HaluEvalBenchmark:
    """HaluEval QA, dialogue, and summarization benchmark adapter."""

    dataset_name: str = "notrichardren/HaluEval"
    split: str = "train"
    configs: tuple[str, ...] = ("qa", "dialogue", "summarization")
    name: str = "halueval"

    def iter_samples(self) -> Iterable[BenchmarkSample]:
        for config in self.configs:
            yield from self._iter_config(config)

    def _iter_config(self, config: str) -> Iterator[BenchmarkSample]:
        for row_index, row in enumerate(
            iter_dataset_rows(self.dataset_name, config_name=config, split=self.split)
        ):
            source_documents = self._source_documents(row, config)
            task = str(row.get("task") or row.get("task_type") or config)

            for label, fields in (
                (False, self._faithful_fields(config)),
                (True, self._hallucinated_fields(config)),
            ):
                output = self._first_text(row, fields)
                if not output:
                    continue
                sample_id = f"{self.name}:{config}:{row_index}:{'hallucinated' if label else 'faithful'}"
                yield BenchmarkSample(
                    sample_id=sample_id,
                    benchmark=self.name,
                    task=task,
                    source_documents=source_documents,
                    llm_output=output,
                    is_hallucinated=label,
                    hallucinated_spans=self._spans(row) if label else [],
                    metadata={"dataset_config": config, "row_index": row_index},
                )

            single_output = self._first_text(row, ("response", "answer", "summary", "output"))
            if single_output and not self._has_pair_fields(row, config):
                label = self._parse_label(row)
                if label is not None:
                    yield BenchmarkSample(
                        sample_id=f"{self.name}:{config}:{row_index}",
                        benchmark=self.name,
                        task=task,
                        source_documents=source_documents,
                        llm_output=single_output,
                        is_hallucinated=label,
                        hallucinated_spans=self._spans(row) if label else [],
                        metadata={"dataset_config": config, "row_index": row_index},
                    )

    def _source_documents(self, row: Mapping[str, Any], config: str) -> list[str]:
        fields_by_config = {
            "qa": ("knowledge", "context", "document", "question"),
            "dialogue": ("knowledge", "context", "dialogue_history", "document"),
            "summarization": ("document", "source", "context", "article"),
        }
        fields = fields_by_config.get(config, ("knowledge", "context", "document", "source"))
        documents: list[str] = []
        for field in fields:
            value = row.get(field)
            if isinstance(value, list):
                documents.extend(str(item).strip() for item in value if str(item).strip())
            elif value:
                documents.append(str(value).strip())
        return documents or [" ".join(str(value) for value in row.values() if isinstance(value, str))]

    def _faithful_fields(self, config: str) -> tuple[str, ...]:
        if config == "summarization":
            return ("right_summary", "reference_summary", "correct_summary")
        if config == "dialogue":
            return ("right_response", "correct_response", "reference_response")
        return ("right_answer", "correct_answer", "reference_answer", "right_response")

    def _hallucinated_fields(self, config: str) -> tuple[str, ...]:
        if config == "summarization":
            return ("hallucinated_summary", "hallucination_summary")
        if config == "dialogue":
            return ("hallucinated_response", "hallucination_response")
        return ("hallucinated_answer", "hallucination_answer", "hallucinated_response")

    def _has_pair_fields(self, row: Mapping[str, Any], config: str) -> bool:
        return bool(self._first_text(row, self._faithful_fields(config))) or bool(
            self._first_text(row, self._hallucinated_fields(config))
        )

    def _first_text(self, row: Mapping[str, Any], fields: tuple[str, ...]) -> str | None:
        for field in fields:
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def _parse_label(self, row: Mapping[str, Any]) -> bool | None:
        for field in ("hallucination", "is_hallucinated", "label", "doc_label"):
            value = row.get(field)
            if value is None:
                continue
            normalized = str(value).strip().lower()
            if normalized in {"1", "true", "yes", "hallucinated", "hallucination"}:
                return True
            if normalized in {"0", "false", "no", "faithful", "right", "correct"}:
                return False
        return None

    def _spans(self, row: Mapping[str, Any]) -> list[Span]:
        raw_spans = row.get("hallucinated_spans") or row.get("spans") or row.get("labels") or []
        if not isinstance(raw_spans, list):
            return []
        spans: list[Span] = []
        for item in raw_spans:
            if not isinstance(item, Mapping):
                continue
            start = item.get("start")
            if start is None:
                start = item.get("char_start")
            end = item.get("end")
            if end is None:
                end = item.get("char_end")
            if isinstance(start, int) and isinstance(end, int) and end > start:
                text = item.get("text")
                spans.append(Span(start=start, end=end, text=str(text) if text else None))
        return spans


__all__ = ["HaluEvalBenchmark"]
