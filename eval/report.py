from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from eval.metrics import PredictionRecord, ReliabilityBin


@dataclass
class BenchmarkReport:
    """Serializable report for one benchmark run."""

    benchmark_name: str
    n_samples: int
    metrics: dict[str, float]
    predictions: list[PredictionRecord]
    reliability_bins: list[ReliabilityBin] = field(default_factory=list)
    throughput: dict[str, float] = field(default_factory=dict)
    worst_k: int = 20

    def to_markdown(self) -> str:
        metric_names = [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "auc_roc",
            "ece",
            "localization_token_f1",
            "latency_p50_ms",
            "latency_p95_ms",
            "latency_p99_ms",
            "throughput_bs1",
            "throughput_bs8",
            "throughput_bs32",
        ]
        rows = [
            "| Benchmark | Samples | "
            + " | ".join(name.replace("_", " ").title() for name in metric_names)
            + " |",
            "|---|---:|" + "---:|" * len(metric_names),
        ]
        values = [self._format_metric(self.metrics.get(name)) for name in metric_names]
        rows.append(f"| {self.benchmark_name} | {self.n_samples} | " + " | ".join(values) + " |")
        rows.append("")
        rows.append("**Worst Failures**")
        rows.append("")
        rows.append("| Sample | Task | Pred | Truth | Probability | Claim Text |")
        rows.append("|---|---|---:|---:|---:|---|")
        for record in self.worst_failures(self.worst_k):
            claim_text = self._failure_claim_text(record).replace("\n", " ").replace("|", "\\|")
            if len(claim_text) > 240:
                claim_text = claim_text[:237] + "..."
            sample_id = record.sample.sample_id.replace("|", "\\|")
            task = record.sample.task.replace("|", "\\|")
            rows.append(
                "| "
                f"{sample_id} | {task} | "
                f"{int(record.predicted_hallucinated)} | "
                f"{int(record.sample.is_hallucinated)} | "
                f"{record.hallucination_probability:.4f} | "
                f"{claim_text} |"
            )
        return "\n".join(rows)

    def save(self, output_dir: str | Path) -> dict[str, Path]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        slug = self.benchmark_name.replace("/", "_")
        predictions_path = output_path / f"{slug}_predictions.jsonl"
        markdown_path = output_path / f"{slug}_report.md"
        json_path = output_path / f"{slug}_report.json"
        calibration_path = output_path / f"{slug}_calibration.png"

        with predictions_path.open("w", encoding="utf-8") as handle:
            for record in self.predictions:
                handle.write(json.dumps(record.to_json(), sort_keys=True) + "\n")
        markdown_path.write_text(self.to_markdown(), encoding="utf-8")
        json_path.write_text(json.dumps(self.to_json(), indent=2, sort_keys=True), encoding="utf-8")
        self.save_calibration_plot(calibration_path)
        return {
            "predictions": predictions_path,
            "markdown": markdown_path,
            "json": json_path,
            "calibration": calibration_path,
        }

    def save_calibration_plot(self, path: str | Path) -> None:
        try:
            import matplotlib.pyplot as plt  # type: ignore[import-untyped]
        except ModuleNotFoundError:
            return

        xs = [bin.mean_probability for bin in self.reliability_bins if bin.count > 0]
        ys = [bin.observed_rate for bin in self.reliability_bins if bin.count > 0]
        counts = [bin.count for bin in self.reliability_bins if bin.count > 0]

        fig, axis = plt.subplots(figsize=(6, 6))
        axis.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1)
        axis.scatter(xs, ys, s=[max(20, count * 8) for count in counts], color="#0072B2")
        axis.set_xlabel("Predicted hallucination probability")
        axis.set_ylabel("Observed hallucination rate")
        axis.set_title(f"Calibration: {self.benchmark_name}")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

    def worst_failures(self, k: int = 20) -> list[PredictionRecord]:
        failures = [
            record
            for record in self.predictions
            if record.predicted_hallucinated != record.sample.is_hallucinated
        ]
        return sorted(
            failures,
            key=lambda record: abs(record.hallucination_probability - 0.5),
            reverse=True,
        )[:k]

    def to_json(self) -> dict[str, Any]:
        return {
            "benchmark_name": self.benchmark_name,
            "n_samples": self.n_samples,
            "metrics": self.metrics,
            "reliability_bins": [asdict(bin) for bin in self.reliability_bins],
            "throughput": self.throughput,
            "worst_failures": [record.to_json() for record in self.worst_failures(self.worst_k)],
        }

    def _format_metric(self, value: float | None) -> str:
        if value is None:
            return "n/a"
        if abs(value) >= 100:
            return f"{value:.1f}"
        return f"{value:.4f}"

    def _failure_claim_text(self, record: PredictionRecord) -> str:
        for claim in record.result.claims:
            if claim.hallucinated_span is not None:
                return claim.claim_text
        if record.result.claims:
            return record.result.claims[0].claim_text
        return record.sample.llm_output


__all__ = ["BenchmarkReport"]
