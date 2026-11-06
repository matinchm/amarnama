"""Celery application: parses uploads, computes the overview analysis and fits slow models."""

from celery import Celery

from app.core.config import settings

celery = Celery(
    "amarnama",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.datasets.tasks", "app.regression.tasks"],
)
celery.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=3600,
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
)
