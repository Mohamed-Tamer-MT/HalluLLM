from __future__ import annotations

import os

TEST_ENV = {
    "APP_NAME": "faithfulness-verifier",
    "ENVIRONMENT": "test",
    "LOG_LEVEL": "INFO",
    "API_HOST": "127.0.0.1",
    "API_PORT": "8000",
    "CORS_ALLOWED_ORIGINS": '["http://testserver"]',
    "DATABASE_URL": "postgresql+asyncpg://user:pass@localhost:5432/test",
    "DATABASE_POOL_SIZE": "1",
    "DATABASE_MAX_OVERFLOW": "0",
    "REDIS_URL": "redis://localhost:6379/0",
    "CELERY_BROKER_URL": "redis://localhost:6379/1",
    "CELERY_RESULT_BACKEND": "redis://localhost:6379/2",
    "MODEL_NAME": "roberta-large-mnli",
    "MODEL_ID": "microsoft/deberta-v3-large-mnli",
    "MODEL_REVISION": "main",
    "MODEL_DEVICE": "cpu",
    "MODEL_MAX_LENGTH": "512",
    "MODEL_SERVER_URL": "http://model-server:9000",
    "MODEL_SERVER_HOST": "0.0.0.0",
    "MODEL_SERVER_PORT": "9000",
    "NLI_BATCH_SIZE": "8",
    "ENTAILMENT_THRESHOLD": "0.7",
    "CONTRADICTION_THRESHOLD": "0.6",
    "NEUTRAL_THRESHOLD": "0.5",
    "HALLUCINATION_THRESHOLD": "0.6",
    "CLAIM_MAX_SENTENCES": "3",
    "LOCALIZATION_WINDOW_TOKENS": "96",
    "JOB_TIMEOUT_SECONDS": "300",
    "REQUEST_TIMEOUT_SECONDS": "30",
}

for key, value in TEST_ENV.items():
    os.environ.setdefault(key, value)
