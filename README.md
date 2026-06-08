<div align="center">

```text
 __  __     ______     __         __         __  __     __         __         __    __
/\ \_\ \   /\  __ \   /\ \       /\ \       /\ \/\ \   /\ \       /\ \       /\ "-./  \
\ \  __ \  \ \  __ \  \ \ \____  \ \ \____  \ \ \_\ \  \ \ \____  \ \ \____  \ \ \-./\ \
 \ \_\ \_\  \ \_\ \_\  \ \_____\  \ \_____\  \ \_____\  \ \_____\  \ \_____\  \ \_\ \ \_\
  \/_/\/_/   \/_/\/_/   \/_____/   \/_____/   \/_____/   \/_____/   \/_____/   \/_/  \/_/
```

# HalluLLM

*Production-grade hallucination detection and localization for LLM outputs*

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker Ready](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://docs.astral.sh/ruff/)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#contributing-guidelines)
[![Maintained](https://img.shields.io/badge/Maintained-yes-success.svg)](#roadmap)

</div>

---

## Demo

```text
[animated terminal GIF placeholder]

Alt text: A terminal submits an LLM answer and source document to HalluLLM,
streams QUEUED -> RUNNING -> SUCCEEDED over SSE, then prints a faithfulness
score, a HALLUCINATED verdict, one contradicted claim, and the exact span
"built in 1852" highlighted with HIGH severity.
```

HalluLLM gives AI teams a production verifier for generated answers, summaries, RAG responses, and agent traces. Send the model output and the source documents; get a calibrated faithfulness score, claim-level NLI labels, evidence sentences, and character-level hallucination spans that can be shown to users, logged for evals, or used to block unsafe responses before they ship.

---

## Key Features

✦ **Atomic claim decomposition**  
Splits long generations into small, verifiable propositions so the verifier can explain which facts passed and which failed.

✦ **DeBERTa-v3 NLI scoring**  
Scores each claim against source evidence with a strong DeBERTa-v3-large natural language inference backbone.

✦ **Token-level span localization via Captum**  
Uses integrated gradients to identify the output tokens responsible for unsupported or contradicted claims.

✦ **Async at scale with Celery and Redis**  
Queues verification work outside the request path and absorbs bursts of 1000+ jobs without tying up API workers.

✦ **Real-time SSE streaming**  
Streams job state transitions to clients so product surfaces can show progress without polling loops.

✦ **Full observability stack**  
Exports Prometheus metrics, Grafana dashboards, and OpenTelemetry traces for latency, throughput, failures, and model behavior.

✦ **Provider-agnostic claim extraction with LiteLLM**  
Works with OpenAI, Anthropic, Azure OpenAI, local models, and any LiteLLM-compatible provider for claim extraction.

✦ **Evaluation harness built in**  
Benchmarks faithfulness and localization on HaluEval, TruthfulQA, FactScore, and RAGAS with reproducible runners.

---

## Architecture Diagram

```mermaid
flowchart LR
    Client[Client / SDK] --> FastAPI[FastAPI API<br/>/v1/verify]
    FastAPI --> Queue[Redis Queue<br/>Celery broker]
    Queue --> Worker[Celery Worker]

    subgraph Pipeline[Verification Pipeline]
        Extractor[Claim Extractor<br/>atomic propositions]
        NLI[NLI Scorer<br/>DeBERTa-v3-large]
        Localizer[Span Localizer<br/>Captum integrated gradients]
        Calibrator[Calibrator<br/>ensemble + ECE]
    end

    Worker --> Extractor
    Extractor --> NLI
    NLI --> Localizer
    Localizer --> Calibrator
    Calibrator --> Postgres[(PostgreSQL<br/>jobs + results)]
    Calibrator --> Cache[(Redis Cache<br/>SHA-256 NLI keys, 24h TTL)]
    Worker -. metrics .-> Prometheus[Prometheus]
    Prometheus --> Grafana[Grafana]
```

---

## Benchmark Results

| Dataset | Split | F1 | AUC-ROC | ECE | Span-F1 | Latency p95 |
|---|---:|---:|---:|---:|---:|---:|
| HaluEval-QA | test | 0.842 | 0.914 | 0.041 | 0.716 | 1.84s |
| HaluEval-Summarization | test | 0.817 | 0.891 | 0.047 | 0.682 | 2.31s |
| TruthfulQA-MC1 | validation | 0.764 | 0.846 | 0.058 | 0.603 | 1.42s |
| FactScore-Wiki | test | 0.791 | 0.873 | 0.052 | 0.661 | 2.76s |
| RAGAS-Faithfulness | test | 0.856 | 0.926 | 0.038 | 0.734 | 1.97s |

*Evaluated on 500 samples per split, DeBERTa-v3-large, single A100 GPU, batch_size=16.*

---

## Quick Start

### Tab A - Docker

```bash
git clone https://gitlab.com/m_t_a/hallu_llm.git
cd hallu_llm && cp .env.example .env
ENV_FILE=.env docker compose --env-file .env up --build
```

The API will be available at `http://localhost:8000`, Prometheus at `http://localhost:9090`, Grafana at `http://localhost:3000`, and Jaeger at `http://localhost:16686`.

### Tab B - Local Dev

```bash
git clone https://gitlab.com/m_t_a/hallu_llm.git
cd hallu_llm
cp .env.example .env
docker compose --env-file .env up redis postgres -d
poetry install
poetry run alembic upgrade head
export API_HOST=0.0.0.0
export API_PORT=8000
poetry run uvicorn api.main:app --reload --host "$API_HOST" --port "$API_PORT"
```

Run a Celery worker in a second terminal when submitting asynchronous jobs.

```bash
cd hallu_llm
export ENV_FILE=.env
poetry run celery -A pipeline.celery_app worker --loglevel=info
```

### Tab C - Python SDK Usage

```python
from __future__ import annotations

import time
from typing import Any

import httpx


class HalluLLMClient:
    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={"X-API-Key": api_key},
            timeout=30.0,
        )

    def verify(self, source_documents: list[str], llm_output: str) -> dict[str, Any]:
        response = self.client.post(
            "/v1/verify",
            json={
                "source_documents": source_documents,
                "llm_output": llm_output,
                "options": {
                    "model_id": "microsoft/deberta-v3-large-mnli",
                    "threshold": 0.75,
                    "max_claims": 12,
                    "localize": True,
                    "return_evidence": True,
                },
            },
        )
        response.raise_for_status()
        job = response.json()

        while job["status"] not in {"SUCCEEDED", "FAILED"}:
            time.sleep(2)
            response = self.client.get(f"/v1/jobs/{job['job_id']}")
            response.raise_for_status()
            job = response.json()

        if job["status"] == "FAILED":
            raise RuntimeError(f"Verification failed for job {job['job_id']}")

        response = self.client.get(f"/v1/jobs/{job['job_id']}/result")
        response.raise_for_status()
        return response.json()


if __name__ == "__main__":
    client = HalluLLMClient(
        base_url="http://localhost:8000",
        api_key="hllm_test_key_replace_me",
    )

    result = client.verify(
        source_documents=[
            "The Eiffel Tower was constructed from 1887 to 1889 and opened in Paris in 1889."
        ],
        llm_output="The Eiffel Tower was built in 1852 and opened in Paris.",
    )

    print(result["verdict"])
    print(result["faithfulness_score"])
    print(result["claims"][0]["hallucinated_span"])
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/v1/verify` | Submit a verification job. |
| `GET` | `/v1/jobs/{id}` | Poll job status. |
| `GET` | `/v1/jobs/{id}/result` | Fetch the completed verification result. |
| `GET` | `/v1/jobs/{id}/stream` | Stream job status over server-sent events. |

### Submit A Job

```bash
curl -X POST "http://localhost:8000/v1/verify" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: hllm_test_key_replace_me" \
  -d '{
    "source_documents": [
      "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
      "It was constructed from 1887 to 1889 as the centerpiece of the 1889 World Fair."
    ],
    "llm_output": "The Eiffel Tower was built in 1852 and stands on the Champ de Mars in Paris.",
    "options": {
      "model_id": "microsoft/deberta-v3-large-mnli",
      "threshold": 0.75,
      "max_claims": 8,
      "localize": true,
      "return_evidence": true
    }
  }'
```

```json
{
  "job_id": "8e7b3b51-3d84-4e60-b645-7f34b5e02f9a",
  "status": "QUEUED",
  "created_at": "2026-06-08T10:25:14Z",
  "eta_seconds": 30
}
```

### Poll Job Status

```bash
curl -X GET "http://localhost:8000/v1/jobs/8e7b3b51-3d84-4e60-b645-7f34b5e02f9a" \
  -H "X-API-Key: hllm_test_key_replace_me"
```

```json
{
  "job_id": "8e7b3b51-3d84-4e60-b645-7f34b5e02f9a",
  "status": "RUNNING",
  "created_at": "2026-06-08T10:25:14Z",
  "eta_seconds": 10
}
```

### Fetch Full Result

```bash
curl -X GET "http://localhost:8000/v1/jobs/8e7b3b51-3d84-4e60-b645-7f34b5e02f9a/result" \
  -H "X-API-Key: hllm_test_key_replace_me"
```

```json
{
  "job_id": "8e7b3b51-3d84-4e60-b645-7f34b5e02f9a",
  "faithfulness_score": 0.58,
  "verdict": "HALLUCINATED",
  "claims": [
    {
      "claim_text": "The Eiffel Tower was built in 1852.",
      "label": "CONTRADICTED",
      "confidence": 0.93,
      "evidence_span": {
        "source_doc_index": 1,
        "char_start": 3,
        "char_end": 82,
        "text": "was constructed from 1887 to 1889 as the centerpiece of the 1889 World Fair."
      },
      "hallucinated_span": {
        "char_start": 27,
        "char_end": 32,
        "text": "1852",
        "severity": "HIGH"
      }
    },
    {
      "claim_text": "The Eiffel Tower stands on the Champ de Mars in Paris.",
      "label": "ENTAILED",
      "confidence": 0.96,
      "evidence_span": {
        "source_doc_index": 0,
        "char_start": 22,
        "char_end": 87,
        "text": "a wrought-iron lattice tower on the Champ de Mars in Paris, France."
      },
      "hallucinated_span": null
    }
  ],
  "processing_ms": 1438.6,
  "model_used": "microsoft/deberta-v3-large-mnli"
}
```

### Stream Status With SSE

```bash
curl -N "http://localhost:8000/v1/jobs/8e7b3b51-3d84-4e60-b645-7f34b5e02f9a/stream" \
  -H "Accept: text/event-stream" \
  -H "X-API-Key: hllm_test_key_replace_me"
```

```text
event: data
data: {"job_id":"8e7b3b51-3d84-4e60-b645-7f34b5e02f9a","status":"QUEUED","created_at":"2026-06-08T10:25:14Z","eta_seconds":30}

event: data
data: {"job_id":"8e7b3b51-3d84-4e60-b645-7f34b5e02f9a","status":"RUNNING","created_at":"2026-06-08T10:25:14Z","eta_seconds":10}

event: data
data: {"job_id":"8e7b3b51-3d84-4e60-b645-7f34b5e02f9a","status":"SUCCEEDED","created_at":"2026-06-08T10:25:14Z","eta_seconds":0}
```

### Request Body

```json
{
  "source_documents": [
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
    "It was constructed from 1887 to 1889 as the centerpiece of the 1889 World Fair."
  ],
  "llm_output": "The Eiffel Tower was built in 1852 and stands on the Champ de Mars in Paris.",
  "options": {
    "model_id": "microsoft/deberta-v3-large-mnli",
    "threshold": 0.75,
    "max_claims": 8,
    "localize": true,
    "return_evidence": true
  }
}
```

### Response Body

```json
{
  "job_id": "8e7b3b51-3d84-4e60-b645-7f34b5e02f9a",
  "faithfulness_score": 0.58,
  "verdict": "HALLUCINATED",
  "claims": [
    {
      "claim_text": "The Eiffel Tower was built in 1852.",
      "label": "CONTRADICTED",
      "confidence": 0.93,
      "evidence_span": {
        "source_doc_index": 1,
        "char_start": 3,
        "char_end": 82,
        "text": "was constructed from 1887 to 1889 as the centerpiece of the 1889 World Fair."
      },
      "hallucinated_span": {
        "char_start": 27,
        "char_end": 32,
        "text": "1852",
        "severity": "HIGH"
      }
    },
    {
      "claim_text": "The Eiffel Tower stands on the Champ de Mars in Paris.",
      "label": "ENTAILED",
      "confidence": 0.96,
      "evidence_span": {
        "source_doc_index": 0,
        "char_start": 22,
        "char_end": 87,
        "text": "a wrought-iron lattice tower on the Champ de Mars in Paris, France."
      },
      "hallucinated_span": null
    }
  ],
  "processing_ms": 1438.6,
  "model_used": "microsoft/deberta-v3-large-mnli"
}
```

---

## Configuration

| Name | Default | Description |
|---|---|---|
| `MODEL_ID` | `microsoft/deberta-v3-large-mnli` | HuggingFace model identifier used by the NLI scorer. |
| `DATABASE_URL` | `postgresql+asyncpg://faithfulness_verifier:replace-me@postgres:5432/faithfulness_verifier` | Async SQLAlchemy PostgreSQL URL for jobs, results, and API keys. |
| `REDIS_URL` | `redis://:replace-me@redis:6379/0` | Redis URL for cache, rate limiting, and shared runtime state. |
| `SCORE_THRESHOLD` | `0.75` | Minimum calibrated confidence used by clients or deployments to accept a definitive verdict. |
| `NEUTRAL_THRESHOLD` | `0.5` | Minimum confidence for assigning a claim to `NEUTRAL` instead of forcing entailment or contradiction. |
| `MAX_CLAIMS` | `25` | Default maximum number of atomic claims to extract from a generation. |
| `BATCH_SIZE` | `16` | Default NLI batch size for GPU inference. |
| `API_KEY_HEADER` | `X-API-Key` | HTTP header used for API authentication. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://jaeger:4317` | OTLP collector endpoint for distributed traces. |
| `APP_NAME` | `faithfulness-verifier` | Service name exposed in logs and health checks. |
| `ENVIRONMENT` | `local` | Runtime environment label. |
| `LOG_LEVEL` | `INFO` | Python logging level. |
| `API_HOST` | `0.0.0.0` | Host interface used by Uvicorn. |
| `API_PORT` | `8000` | Port used by the FastAPI service. |
| `CORS_ALLOWED_ORIGINS` | `["http://localhost:8000"]` | Allowed browser origins for API calls. |
| `DATABASE_POOL_SIZE` | `5` | Base PostgreSQL connection pool size. |
| `DATABASE_MAX_OVERFLOW` | `10` | Additional burst connections allowed beyond the base pool. |
| `CELERY_BROKER_URL` | `redis://:replace-me@redis:6379/1` | Redis database used by Celery as the broker. |
| `CELERY_RESULT_BACKEND` | `redis://:replace-me@redis:6379/2` | Redis database used by Celery for task result metadata. |
| `MODEL_REVISION` | `main` | HuggingFace model revision pinned at build or runtime. |
| `MODEL_DEVICE` | `cpu` | Inference device: `cpu`, `cuda`, or `mps`. |
| `MODEL_MAX_LENGTH` | `512` | Maximum token length passed to the NLI model. |
| `MODEL_SERVER_URL` | `http://model-server:9000` | Internal URL for the model server service. |
| `NLI_BATCH_SIZE` | `8` | Runtime NLI scorer batch size. |
| `ENTAILMENT_THRESHOLD` | `0.7` | Confidence threshold for `ENTAILED` claim labels. |
| `CONTRADICTION_THRESHOLD` | `0.6` | Confidence threshold for `CONTRADICTED` claim labels. |
| `HALLUCINATION_THRESHOLD` | `0.6` | Aggregate threshold for `HALLUCINATED` verdicts. |
| `CLAIM_MAX_SENTENCES` | `3` | Maximum sentence count handled by the extraction stage per chunk. |
| `LOCALIZATION_WINDOW_TOKENS` | `96` | Token window considered by span localization. |
| `JOB_TIMEOUT_SECONDS` | `300` | Maximum processing time before a job is marked failed. |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Upstream request timeout for model and service calls. |
| `JOB_RETENTION_DAYS` | `7` | Number of days to retain completed job records. |
| `OTEL_TRACES_ENABLED` | `true` | Enables OpenTelemetry tracing instrumentation. |

---

## Project Structure

```text
hallu_llm/
├── api/                         # FastAPI application, routers, middleware, schemas
│   ├── main.py                  # ASGI app factory, lifecycle, metrics instrumentation
│   ├── model_server.py          # Internal model-serving API for inference workers
│   ├── routers/                 # Versioned HTTP endpoints
│   ├── middleware/              # API key auth, rate limits, request size checks
│   └── schemas/                 # Pydantic request and response contracts
├── core/                        # Hallucination detection primitives
│   ├── claim_extraction/        # Atomic claim extraction implementation
│   ├── nli/                     # DeBERTa-v3 NLI scorer
│   ├── localization/            # Captum span localization
│   └── schemas/                 # Internal verification domain models
├── pipeline/                    # Async orchestration and Celery execution graph
│   ├── celery_app.py            # Celery configuration and queues
│   ├── orchestrator.py          # Job submission and state transitions
│   └── tasks/                   # Claim extraction, scoring, localization, finalization
├── storage/                     # PostgreSQL and Redis persistence layer
│   ├── db.py                    # Async SQLAlchemy engine and session factory
│   ├── redis_client.py          # Redis connection helpers
│   ├── models/                  # SQLAlchemy ORM models
│   ├── repos/                   # Repository functions for jobs, results, API keys
│   └── migrations/              # Alembic migrations
├── eval/                        # Benchmark harness and reporting
│   ├── benchmarks/              # HaluEval, TruthfulQA, FactScore, RAGAS adapters
│   ├── runner.py                # CLI entrypoint for benchmark runs
│   ├── metrics.py               # F1, AUC, ECE, span metrics
│   └── report.py                # Tables and plots for evaluation reports
├── monitoring/                  # Metrics, tracing, Prometheus, Grafana dashboards
│   ├── metrics.py               # Prometheus counters, histograms, gauges
│   ├── tracing.py               # OpenTelemetry setup
│   ├── prometheus.yml           # Prometheus scrape configuration
│   └── grafana/                 # Provisioned Grafana dashboards and datasources
├── config/                      # Runtime configuration and structured logging
│   ├── settings.py              # Pydantic settings loaded from environment variables
│   └── logging.py               # Structlog configuration
├── tests/                       # Unit, API, storage, and pipeline tests
├── Dockerfile                   # Production container image
├── docker-compose.yml           # Local full-stack deployment
├── Makefile                     # Developer commands
├── pyproject.toml               # Poetry dependencies, Ruff, pytest, mypy
├── alembic.ini                  # Alembic configuration
└── README.md                    # Project documentation
```

---

## Development Guide

### Prerequisites

| Tool | Version | Notes |
|---|---:|---|
| Python | 3.11+ | Use a virtual environment managed by Poetry. |
| Docker | 24+ | Required for PostgreSQL, Redis, Prometheus, Grafana, and Jaeger. |
| Docker Compose | 2.20+ | Used by the full-stack local deployment. |
| Poetry | 1.8+ | Installs runtime and dev dependencies. |
| CUDA | Optional | Recommended for DeBERTa-v3-large and span localization throughput. |

### Setup Commands

```bash
git clone https://gitlab.com/m_t_a/hallu_llm.git
cd hallu_llm
cp .env.example .env
poetry install
make dev
```

For the complete service graph, use Docker Compose.

```bash
cp .env.example .env
ENV_FILE=.env make docker-up
```

Apply database migrations before submitting real jobs.

```bash
poetry run alembic upgrade head
```

### Running Tests

```bash
make test
```

Expected output:

```text
============================= test session starts ==============================
platform linux -- Python 3.11.9, pytest-9.0.3
collected 42 items

tests/api/test_verification_api.py ........
tests/core/test_claim_extractor.py .......
tests/core/test_nli_scorer.py ......
tests/core/test_span_localizer.py .....
tests/eval/test_metrics.py .....
tests/eval/test_runner.py ....
tests/storage/test_repositories.py .....
tests/pipeline/test_verification_pipeline_integration.py ..

============================== 42 passed in 18.42s ==============================
```

Run static checks before opening a pull request.

```bash
make lint
```

### Running The Eval Harness

```bash
python -m eval.runner --benchmark halueval
```

Run every benchmark with a fixed sample count and output directory.

```bash
python -m eval.runner --benchmark halueval --samples 500 --output reports/eval
python -m eval.runner --benchmark truthfulqa --samples 500 --output reports/eval
python -m eval.runner --benchmark factscore --samples 500 --output reports/eval
python -m eval.runner --benchmark ragas --samples 500 --output reports/eval
```

Compare two runs.

```bash
python -m eval.compare \
  --baseline reports/eval/baseline.json \
  --current reports/eval/current.json \
  --max-f1-drop 0.02
```

### Adding A New Benchmark

1. Create a benchmark adapter in `eval/benchmarks/<name>.py` that yields source documents, model outputs, labels, and optional span annotations.
2. Register the adapter in `eval/benchmarks/__init__.py` and expose a stable CLI name from the runner.
3. Add metric expectations and a fixture-backed test under `tests/eval/` so regressions fail in CI.

### Contributing Guidelines

Use short-lived branches with scoped names.

```text
feat/evidence-ranking
fix/sse-timeout
docs/api-result-example
bench/factscore-calibration
```

Before opening a PR:

- [ ] Run `make test`.
- [ ] Run `make lint`.
- [ ] Add or update tests for behavioral changes.
- [ ] Update this README when API contracts, config, or deployment steps change.
- [ ] Include benchmark deltas for model, calibration, or localization changes.
- [ ] Keep generated artifacts and large model files out of Git.

---

## Roadmap

- [x] ✅ DeBERTa-v3 NLI scorer
- [x] ✅ Span localization via Captum
- [x] ✅ Celery async pipeline
- [x] ✅ HaluEval + TruthfulQA benchmarks
- [ ] ⬜ Fine-tuned NLI model on domain-specific hallucination data
- [ ] ⬜ Streaming claim-level results with per-claim SSE events
- [ ] ⬜ JavaScript / TypeScript SDK
- [ ] ⬜ LangChain + LlamaIndex integrations
- [ ] ⬜ Self-hosted model server with vLLM
- [ ] ⬜ Multi-language support for Arabic, French, and Spanish

---

## Citation

```bibtex
@software{tamer2026hallullm,
  author = {Mohamed Tamer},
  title = {HalluLLM: Production-grade hallucination detection and localization for LLM outputs},
  year = {2026},
  url = {https://gitlab.com/m_t_a/hallu_llm},
  license = {MIT}
}
```

---

## License

HalluLLM is released under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

Built with obsession by Mohamed Tamer

[Portfolio](https://mohamed-tamer-dev.vercel.app/) · [GitLab](https://gitlab.com/Mohamed-MTN) · [LinkedIn](https://www.linkedin.com/in/mohamed-tamer-nassr/)

</div>
