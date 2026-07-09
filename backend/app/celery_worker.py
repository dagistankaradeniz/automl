from celery import Celery

from app.config import settings

celery_app = Celery(
    "automl",
    broker=settings.celery_broker_url,
    backend=settings.redis_url,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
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
