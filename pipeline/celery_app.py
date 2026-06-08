import os

from celery import Celery
from celery.schedules import crontab
from celery.signals import setup_logging as celery_setup_logging
from celery.signals import worker_process_shutdown

from config.logging import configure_logging
from config.settings import get_settings
from monitoring.metrics import mark_process_dead, register_queue_depth_gauge, start_metrics_server
from monitoring.tracing import setup_tracing

settings = get_settings()
configure_logging(settings)
setup_tracing(settings)
register_queue_depth_gauge()
if os.getenv("PROMETHEUS_METRICS_PORT"):
    start_metrics_server(int(os.environ["PROMETHEUS_METRICS_PORT"]))

celery_app = Celery(
    "faithfulness_verifier",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)
celery_app.conf.update(
    imports=("pipeline.tasks",),
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    worker_prefetch_multiplier=1,
    task_time_limit=120,
    task_soft_time_limit=90,
    broker_connection_retry_on_startup=True,
    beat_schedule={
        "purge-old-verification-jobs": {
            "task": "pipeline.tasks.purge_old_jobs_task",
            "schedule": crontab(hour=2, minute=0),
            "kwargs": {"days": settings.job_retention_days},
        }
    },
)
app = celery_app


@celery_setup_logging.connect
def configure_celery_logging(**_: object) -> None:
    configure_logging(settings)


@worker_process_shutdown.connect
def cleanup_prometheus_process(pid: int | None = None, **_: object) -> None:
    if pid is not None:
        mark_process_dead(pid)
