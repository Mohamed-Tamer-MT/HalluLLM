from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(validation_alias="APP_NAME")
    environment: Literal["local", "dev", "staging", "prod", "test"] = Field(
        validation_alias="ENVIRONMENT"
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        validation_alias="LOG_LEVEL"
    )

    api_host: str = Field(validation_alias="API_HOST")
    api_port: int = Field(gt=0, le=65535, validation_alias="API_PORT")
    cors_allowed_origins: list[str] = Field(validation_alias="CORS_ALLOWED_ORIGINS")

    database_url: str = Field(validation_alias="DATABASE_URL")
    database_pool_size: int = Field(gt=0, validation_alias="DATABASE_POOL_SIZE")
    database_max_overflow: int = Field(ge=0, validation_alias="DATABASE_MAX_OVERFLOW")

    redis_url: str = Field(validation_alias="REDIS_URL")
    celery_broker_url: str = Field(validation_alias="CELERY_BROKER_URL")
    celery_result_backend: str = Field(validation_alias="CELERY_RESULT_BACKEND")

    model_name: str = Field(validation_alias="MODEL_NAME")
    model_id: str = Field(
        default="microsoft/deberta-v3-large-mnli",
        validation_alias="MODEL_ID",
    )
    model_revision: str = Field(validation_alias="MODEL_REVISION")
    model_device: Literal["cpu", "cuda", "mps"] = Field(validation_alias="MODEL_DEVICE")
    model_max_length: int = Field(gt=0, validation_alias="MODEL_MAX_LENGTH")
    model_server_url: str = Field(validation_alias="MODEL_SERVER_URL")
    model_server_host: str = Field(validation_alias="MODEL_SERVER_HOST")
    model_server_port: int = Field(gt=0, le=65535, validation_alias="MODEL_SERVER_PORT")

    nli_batch_size: int = Field(gt=0, validation_alias="NLI_BATCH_SIZE")
    entailment_threshold: float = Field(ge=0.0, le=1.0, validation_alias="ENTAILMENT_THRESHOLD")
    contradiction_threshold: float = Field(
        ge=0.0, le=1.0, validation_alias="CONTRADICTION_THRESHOLD"
    )
    neutral_threshold: float = Field(ge=0.0, le=1.0, validation_alias="NEUTRAL_THRESHOLD")
    hallucination_threshold: float = Field(
        ge=0.0, le=1.0, validation_alias="HALLUCINATION_THRESHOLD"
    )

    claim_max_sentences: int = Field(gt=0, validation_alias="CLAIM_MAX_SENTENCES")
    localization_window_tokens: int = Field(gt=0, validation_alias="LOCALIZATION_WINDOW_TOKENS")
    job_timeout_seconds: int = Field(gt=0, validation_alias="JOB_TIMEOUT_SECONDS")
    request_timeout_seconds: int = Field(gt=0, validation_alias="REQUEST_TIMEOUT_SECONDS")
    job_retention_days: int = Field(
        default=7,
        gt=0,
        validation_alias="JOB_RETENTION_DAYS",
    )

    otel_service_name: str = Field(
        default="faithfulness-verifier",
        validation_alias="OTEL_SERVICE_NAME",
    )
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None,
        validation_alias="OTEL_EXPORTER_OTLP_ENDPOINT",
    )
    otel_traces_enabled: bool = Field(
        default=True,
        validation_alias="OTEL_TRACES_ENABLED",
    )

    @field_validator("database_url")
    @classmethod
    def require_async_postgres_url(cls, value: str) -> str:
        if not value.startswith("postgresql+asyncpg://"):
            raise ValueError("DATABASE_URL must use the postgresql+asyncpg:// SQLAlchemy driver")
        return value

    @field_validator("redis_url", "celery_broker_url", "celery_result_backend")
    @classmethod
    def require_redis_url(cls, value: str) -> str:
        if not value.startswith("redis://") and not value.startswith("rediss://"):
            raise ValueError("Redis URLs must use redis:// or rediss://")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
