from celery import Celery
from celery.signals import worker_init

from app.config import get_settings, validate_model_settings

settings = get_settings()

celery_app = Celery(
    "klarixa_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_always_eager=settings.celery_task_always_eager,
    task_soft_time_limit=settings.celery_soft_time_limit,
    task_time_limit=settings.celery_time_limit,
)


@worker_init.connect
def _validate_worker_startup(**_kwargs) -> None:
    validate_model_settings(get_settings())
