from celery import Celery
from kombu import Queue

from app.config import settings
from app.services.automl.registry import LIBRARY_QUEUES

celery_app = Celery(
    "automl",
    broker=settings.celery_broker_url,
    backend=settings.redis_url,
    include=["app.tasks"],
)

# One queue per AutoML library plus a lightweight "default" queue for
# library-agnostic orchestration (dataset processing, EDA, schedule polling).
# Each library's worker image consumes only its own queue via `-Q <library>`;
# the lean image consumes `-Q default`. Model-touching tasks are routed
# per-call with an explicit `queue=` (the library depends on the project at
# runtime, so static task-name routing doesn't fit).
_queues = [Queue("default")] + [Queue(q) for q in sorted(set(LIBRARY_QUEUES.values()))]

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_queues=_queues,
    task_default_queue="default",
    # AutoGluon's parallel model fitting (loky/joblib) redirects child-process
    # output via sys.stdout.fileno(). Celery's default stdout/stderr hijacking
    # replaces sys.stdout with a LoggingProxy that has no fileno(), which crashes
    # every bagged model fit ("'LoggingProxy' object has no attribute 'fileno'").
    worker_redirect_stdouts=False,
    beat_schedule={
        "poll-training-schedules": {
            "task": "app.tasks.check_schedules",
            "schedule": 60.0,  # evaluate due cron schedules every minute
        },
    },
)
