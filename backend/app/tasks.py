import sys
import uuid
import shutil
from datetime import datetime
from pathlib import Path

from celery import signals

from app.celery_worker import celery_app
from app.config import settings
from app.database import SyncSession
from app.models.db_models import (
    Dataset, ModelRecord, Project, TrainingStatus, ModelStatus, TrainingSchedule, PredictionJob,
)
from app.services.file_service import load_full_data
from app.services.eda_service import run_eda
from app.services.bias_service import run_bias_detection
from app.services.data_prep import prepare_data
from app.services.automl.registry import get_backend, LIBRARY_QUEUES

# NOTE: no AutoML library is imported at module scope. Backends are resolved
# lazily via get_backend() only inside the task body, so this module (and every
# worker/beat/API process that imports it) stays free of heavy ML deps — only
# the correct per-library worker ever imports its adapter.


STUCK_STATUSES = {"processing"}


def _this_worker_queue() -> str | None:
    """The single `-Q <name>` this worker process was started with (see each
    `celery_worker_*` service's command in docker-compose.yml) — every
    worker consumes exactly one queue. None if not found (e.g. celery beat,
    or running outside a `celery worker` command)."""
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg in ("-Q", "--queues") and i + 1 < len(argv):
            return argv[i + 1].split(",")[0].strip()
        if arg.startswith("--queues="):
            return arg.split("=", 1)[1].split(",")[0].strip()
    return None


@signals.worker_process_init.connect
def reset_stuck_datasets(**kwargs):
    """Runs on every worker process boot — cleans up datasets orphaned by a
    crash/restart mid-task. Must be scoped to what THIS worker could actually
    have orphaned: only train_models_task/train_timeseries_task run on a
    library queue (h2o/flaml/pycaret/tpot/autogluon), routed per-call based
    on the project's automl_library — so a library worker can only match
    "processing" datasets under projects using that same library. The
    "default" queue (process_dataset/run_eda_task/check_schedules — see
    celery_worker.py) never trains anything itself, so it excludes datasets
    with live training_progress instead, to avoid clobbering an in-flight
    training run on some OTHER (untouched) library queue just because this
    unrelated worker restarted. Before this scoping, restarting ANY one
    worker (e.g. to pick up an unrelated code change) reset EVERY
    "processing" dataset project-wide, killing real, healthy training runs
    on other queues as collateral damage — confirmed the hard way twice."""
    queue = _this_worker_queue()
    session = SyncSession()
    try:
        q = session.query(Dataset).filter(Dataset.status.in_(STUCK_STATUSES))
        if queue and queue != "default":
            q = q.join(Project, Dataset.project_id == Project.id).filter(Project.automl_library == queue)
        else:
            q = q.filter(Dataset.training_progress.is_(None))
        stuck = q.all()
        for ds in stuck:
            ds.status = "failed"
            ds.training_progress = None
            # A worker process only starts fresh on boot/restart — if a
            # dataset was still "processing" at that moment, its task's
            # worker died mid-run (crash, restart, OOM) rather than the
            # training itself failing, so say that plainly instead of
            # leaving error_message blank (which the UI falls back to a
            # generic "check the logs" message for).
            ds.error_message = "Training was interrupted by a worker restart. Please retry."
        session.commit()
        if stuck:
            print(f"[startup] Reset {len(stuck)} stuck dataset(s) from processing to failed")
    except Exception as e:
        session.rollback()
        print(f"[startup] Failed to reset stuck datasets: {e}")
    finally:
        session.close()


@celery_app.task(bind=True, soft_time_limit=7200, time_limit=7800, acks_late=True, reject_on_worker_lost=True)
def process_dataset(self, dataset_id: str):
    session = SyncSession()
    try:
        dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if not dataset:
            raise ValueError(f"Dataset {dataset_id} not found")

        dataset.status = "processing"
        session.commit()

        df = load_full_data(dataset.file_path)
        dataset.row_count = len(df)
        dataset.column_count = len(df.columns)

        cols_meta = {}
        for col in df.columns:
            cols_meta[str(col)] = {
                "dtype": str(df[col].dtype),
                "missing": int(df[col].isnull().sum()),
                "unique": int(df[col].nunique()),
            }
        dataset.columns_meta = cols_meta
        dataset.status = "ready"
        session.commit()
        return {"row_count": len(df), "column_count": len(df.columns)}
    except Exception as e:
        session.rollback()
        dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if dataset:
            dataset.status = "failed"
            session.commit()
        raise e
    finally:
        session.close()


@celery_app.task(bind=True, soft_time_limit=7200, time_limit=7800, acks_late=True, reject_on_worker_lost=True)
def run_eda_task(self, dataset_id: str):
    session = SyncSession()
    try:
        dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if not dataset:
            raise ValueError(f"Dataset {dataset_id} not found")

        df = load_full_data(dataset.file_path)
        eda_results = run_eda(df, dataset.target_column)
        dataset.eda_results = eda_results
        dataset.bias_report = run_bias_detection(df, dataset.target_column, dataset.problem_type)
        dataset.status = "eda_complete"
        session.commit()
        return eda_results
    except Exception as e:
        session.rollback()
        dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if dataset:
            dataset.status = "failed"
            session.commit()
        raise e
    finally:
        session.close()


# --------------------------------------------------------------------------- #
# Generic RPC: run any backend method on this (library-specific) worker for the
# API. Args are JSON-only (model_path/file_path/model_name/inline records); the
# worker loads any dataset off the shared data volume itself.
# --------------------------------------------------------------------------- #
@celery_app.task(bind=True, soft_time_limit=1800, time_limit=1860)
def automl_dispatch_task(self, library: str, method: str, kwargs: dict):
    backend = get_backend(library)
    return getattr(backend, method)(**kwargs)


# acks_late=False + reject_on_worker_lost=False: if the worker is OOM-killed
# (SIGKILL) mid-fit, the task must NOT be redelivered — otherwise it retries,
# OOMs again, and loops forever with the dataset stuck in "processing". On worker
# respawn, reset_stuck_datasets() marks the orphaned dataset "failed".
@celery_app.task(bind=True, soft_time_limit=7200, time_limit=7800, acks_late=False, reject_on_worker_lost=False)
def train_models_task(self, library: str, dataset_id: str, target: str, problem_type: str, time_limit: int,
                      metric: str = "auto", presets: str = "medium_quality",
                      hyperparameters: dict | None = None,
                      notes: str | None = None, tags: list | None = None, version: str | None = None,
                      drop_missing_target: bool = False):
    buffer = max(300, time_limit // 2)
    self.request.soft_time_limit = time_limit + buffer
    self.request.time_limit = time_limit + buffer + 60

    session = SyncSession()
    try:
        dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if not dataset:
            raise ValueError(f"Dataset {dataset_id} not found")

        project_id = dataset.project_id
        file_path = dataset.file_path
        preprocessing_config = dataset.preprocessing_config
        excluded_features = dataset.excluded_features or []
        dataset.status = "processing"
        dataset.error_message = None
        # Non-null (not None) from the same commit that flips status to
        # "processing" — reset_stuck_datasets()'s default-queue branch relies
        # on this being non-null to recognize "a training task genuinely owns
        # this" immediately, with no gap before the first real progress tick.
        dataset.training_progress = {"current_model": None, "models_done": 0, "elapsed_seconds": 0.0, "time_limit": time_limit, "percent": 0.0}
        session.commit()
        session.close()

        df = load_full_data(file_path)
        # Generic split + leakage-free imputation (fit on train only). Problem-
        # type resolution is left to the backend adapter (library-internal).
        train_df, val_df, test_df, imputers = prepare_data(
            df, target, problem_type, drop_missing_target=drop_missing_target,
            preprocessing_config=preprocessing_config, excluded_features=excluded_features,
        )

        backend = get_backend(library)
        training_result = backend.run_training(
            dataset_id, train_df, val_df, test_df, target, problem_type, time_limit, metric, presets,
            hyperparameters, imputers, excluded_features,
        )
        run_id = training_result.get("run_id", "")

        # Reclaim disk from previous runs of this dataset (their ModelRecords are
        # about to be replaced, orphaning their model files).
        dataset_model_dir = Path(settings.model_dir) / dataset_id
        if dataset_model_dir.is_dir():
            for old_run in dataset_model_dir.iterdir():
                if old_run.is_dir() and old_run.name != run_id:
                    shutil.rmtree(old_run, ignore_errors=True)

        # Default: one shared predictor directory for the whole run (AutoGluon's
        # "one directory, model= selects a member" convention). A backend whose
        # models can't share a directory (e.g. H2O — every model is its own
        # saved artifact) sets its own "model_path" per entry in run_training's
        # result to override this.
        run_dir = str(Path(settings.model_dir) / dataset_id / run_id)

        session = SyncSession()
        session.query(ModelRecord).filter(ModelRecord.dataset_id == uuid.UUID(dataset_id)).delete()
        for rank, model_data in enumerate(training_result["models"]):
            session.add(ModelRecord(
                project_id=project_id,
                dataset_id=uuid.UUID(dataset_id),
                model_name=model_data["model_name"],
                model_path=model_data.get("model_path") or run_dir,
                status=TrainingStatus.completed.value,
                model_status=ModelStatus.candidate.value,
                metrics=model_data["metrics"],
                speed_metrics=model_data["speed_metrics"],
                leaderboard_rank=rank + 1,
                training_time_seconds=training_result["training_time_seconds"],
                notes=notes,
                tags=tags or [],
                version=version,
            ))

        dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if dataset:
            dataset.target_column = target
            # Keep the coarse choice ("classification"/"regression"); the library-
            # resolved label (binary/multiclass) is fetched on demand via the adapter.
            dataset.problem_type = problem_type
            dataset.status = "ready"
            dataset.error_message = None
            dataset.training_progress = None
        session.commit()
        return training_result
    except Exception as e:
        try:
            session.rollback()
        except Exception:
            pass
        try:
            session = SyncSession()
            dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
            if dataset:
                dataset.status = "failed"
                dataset.error_message = str(e)
                dataset.training_progress = None
                session.commit()
        except Exception:
            pass
        raise e
    finally:
        try:
            session.close()
        except Exception:
            pass


@celery_app.task(bind=True, soft_time_limit=7200, time_limit=7800, acks_late=False, reject_on_worker_lost=False)
def train_timeseries_task(self, library: str, dataset_id: str, target: str, timestamp_column: str,
                          item_id_column: str | None, forecast_horizon: int, freq: str | None,
                          time_limit: int, metric: str = "auto", presets: str = "medium_quality",
                          notes: str | None = None, tags: list | None = None, version: str | None = None):
    """Mirrors train_models_task for the time-series flow — see that task's
    acks_late/reject_on_worker_lost comment for why those are both False."""
    buffer = max(300, time_limit // 2)
    self.request.soft_time_limit = time_limit + buffer
    self.request.time_limit = time_limit + buffer + 60

    session = SyncSession()
    try:
        dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if not dataset:
            raise ValueError(f"Dataset {dataset_id} not found")

        project_id = dataset.project_id
        file_path = dataset.file_path
        dataset.status = "processing"
        dataset.error_message = None
        # See train_models_task's identical comment — non-null from this same
        # commit so reset_stuck_datasets()'s default-queue branch never has a
        # gap where it could mistake this for an orphaned process_dataset/
        # run_eda_task run.
        dataset.training_progress = {"current_model": None, "models_done": 0, "elapsed_seconds": 0.0, "time_limit": time_limit, "percent": 0.0}
        session.commit()
        session.close()

        df = load_full_data(file_path)
        backend = get_backend(library)
        training_result = backend.run_timeseries_training(
            dataset_id, df, target, timestamp_column, item_id_column, forecast_horizon, freq,
            time_limit, metric, presets,
        )
        run_id = training_result.get("run_id", "")

        dataset_model_dir = Path(settings.model_dir) / dataset_id
        if dataset_model_dir.is_dir():
            for old_run in dataset_model_dir.iterdir():
                if old_run.is_dir() and old_run.name != run_id:
                    shutil.rmtree(old_run, ignore_errors=True)

        # Default: one shared predictor directory for the whole run (AutoGluon's
        # "one directory, model= selects a member" convention). A backend whose
        # models can't share a directory (e.g. H2O — every model is its own
        # saved artifact) sets its own "model_path" per entry in run_training's
        # result to override this.
        run_dir = str(Path(settings.model_dir) / dataset_id / run_id)

        session = SyncSession()
        session.query(ModelRecord).filter(ModelRecord.dataset_id == uuid.UUID(dataset_id)).delete()
        for rank, model_data in enumerate(training_result["models"]):
            session.add(ModelRecord(
                project_id=project_id,
                dataset_id=uuid.UUID(dataset_id),
                model_name=model_data["model_name"],
                model_path=model_data.get("model_path") or run_dir,
                status=TrainingStatus.completed.value,
                model_status=ModelStatus.candidate.value,
                metrics=model_data["metrics"],
                speed_metrics=model_data["speed_metrics"],
                leaderboard_rank=rank + 1,
                training_time_seconds=training_result["training_time_seconds"],
                notes=notes,
                tags=tags or [],
                version=version,
            ))

        dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if dataset:
            dataset.target_column = target
            dataset.problem_type = "timeseries"
            dataset.timeseries_config = {
                "timestamp_column": timestamp_column,
                "item_id_column": item_id_column,
                "forecast_horizon": forecast_horizon,
                "freq": freq,
            }
            dataset.status = "ready"
            dataset.error_message = None
        session.commit()
        return training_result
    except Exception as e:
        try:
            session.rollback()
        except Exception:
            pass
        try:
            session = SyncSession()
            dataset = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
            if dataset:
                dataset.status = "failed"
                dataset.error_message = str(e)
                dataset.training_progress = None
                session.commit()
        except Exception:
            pass
        raise e
    finally:
        try:
            session.close()
        except Exception:
            pass


@celery_app.task(bind=True, soft_time_limit=7200, time_limit=7800, acks_late=False, reject_on_worker_lost=False)
def batch_score_task(self, library: str, job_id: str):
    """Score an entire uploaded data source in the background, with progress.

    Results stream to a CSV on disk (not the DB), so this scales to large files.
    Like train_models_task, this must NOT be redelivered on worker loss.
    """
    session = SyncSession()
    try:
        job = session.query(PredictionJob).filter(PredictionJob.id == uuid.UUID(job_id)).first()
        if not job:
            raise ValueError(f"PredictionJob {job_id} not found")

        job.status = "running"
        session.commit()

        dataset = session.query(Dataset).filter(Dataset.id == job.source_dataset_id).first()
        if not dataset:
            raise ValueError("Source dataset not found")

        if job.model_id:
            model = session.query(ModelRecord).filter(ModelRecord.id == job.model_id).first()
        else:
            model = (
                session.query(ModelRecord)
                .filter(ModelRecord.project_id == job.project_id)
                .order_by(ModelRecord.leaderboard_rank.asc())
                .first()
            )
        if not model or not model.model_path:
            raise ValueError("No trained model available for this project")

        model_path = model.model_path
        file_path = dataset.file_path
        target = job.target_column or dataset.target_column
        model_name = model.model_name
        job.model_id = model.id
        job.model_name = model.model_name
        session.commit()

        df = load_full_data(file_path)
        job.total_rows = len(df)
        session.commit()

        out_path = str(Path(settings.batch_results_dir) / str(job.source_dataset_id) / f"{job_id}.csv")

        def progress(done: int, total: int):
            job.processed_rows = done
            session.commit()

        backend = get_backend(library)
        backend.score_to_csv(model_path, df, out_path, target, chunk_size=20000,
                             progress_cb=progress, model_name=model_name)

        job.result_path = out_path
        job.processed_rows = job.total_rows
        job.status = "completed"
        session.commit()
        return {"rows": job.total_rows}
    except Exception as e:
        try:
            session.rollback()
        except Exception:
            pass
        try:
            job = session.query(PredictionJob).filter(PredictionJob.id == uuid.UUID(job_id)).first()
            if job:
                job.status = "failed"
                job.error_message = str(e)
                session.commit()
        except Exception:
            pass
        raise e
    finally:
        session.close()


def _compute_next_run(cron_expression: str, base: datetime) -> datetime | None:
    from croniter import croniter
    try:
        return croniter(cron_expression, base).get_next(datetime)
    except (ValueError, KeyError):
        return None


@celery_app.task(name="app.tasks.check_schedules")
def check_schedules():
    """Celery Beat entrypoint (runs every minute): enqueue training for any
    schedule that is due, routing to the project's AutoML-library queue."""
    now = datetime.utcnow()
    session = SyncSession()
    triggered = 0
    try:
        schedules = session.query(TrainingSchedule).filter(TrainingSchedule.active.is_(True)).all()
        for sched in schedules:
            if sched.next_run_at is None:
                sched.next_run_at = _compute_next_run(sched.cron_expression, now)
                continue
            if sched.next_run_at > now:
                continue

            target = sched.target_column or (sched.dataset.target_column if sched.dataset else None)
            problem_type = sched.problem_type or (sched.dataset.problem_type if sched.dataset else None)
            if not target or not problem_type:
                sched.next_run_at = _compute_next_run(sched.cron_expression, now)
                continue

            library = (sched.project.automl_library if sched.project else None) or "autogluon"
            train_models_task.apply_async(
                args=[
                    library,
                    str(sched.dataset_id),
                    target,
                    problem_type,
                    sched.time_limit or 3600,
                    "auto",
                    sched.presets or "medium_quality",
                    None,
                    f"Scheduled run ({sched.cron_expression})",
                    ["scheduled"],
                    None,
                    True,  # drop_missing_target: unattended run, can't prompt the user
                ],
                queue=LIBRARY_QUEUES.get(library, library),
            )
            sched.last_run_at = now
            sched.next_run_at = _compute_next_run(sched.cron_expression, now)
            triggered += 1

        session.commit()
        if triggered:
            print(f"[beat] Triggered {triggered} scheduled training run(s)")
        return {"triggered": triggered}
    except Exception as e:
        session.rollback()
        print(f"[beat] check_schedules failed: {e}")
        raise
    finally:
        session.close()
