"""Shared training-progress reporting for adapters whose underlying AutoML
call gives no per-model fit hook to plug into directly (unlike AutoGluon,
which invokes TrainingProgressCallback itself before/after every model).
Used by H2O, PyCaret, TPOT and FLAML so Dataset.training_progress doesn't
stay None for an entire run — which otherwise leaves TrainingPage.tsx's
banner stuck on a static "Starting…" no matter how long training actually
takes, making a genuinely-running job look hung.

Imported only inside per-library workers (via the lazy registry), same as
everything else under app/services/automl/.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Callable

from app.database import SyncSession
from app.models.db_models import Dataset


def write_progress(
    dataset_id: str, current_model: str | None, models_done: int,
    elapsed_seconds: float, time_limit: int | None, percent: float | None = None,
) -> None:
    """Low-level writer, also usable directly from a synchronous per-candidate
    loop (see flaml_backend.py) where the loop iteration itself is the natural
    checkpoint and a background poller thread would be redundant.

    `percent=None` auto-estimates from elapsed/time_limit (capped at 95, since
    "done" is signaled by tasks.py resetting training_progress to None on
    completion, not by this reaching 100) — pass an explicit value for a more
    precise, count-based estimate (e.g. candidates_done / total_candidates).
    """
    if percent is None and time_limit:
        percent = min(95.0, (elapsed_seconds / time_limit) * 100)
    session = SyncSession()
    try:
        ds = session.query(Dataset).filter(Dataset.id == uuid.UUID(dataset_id)).first()
        if ds:
            ds.training_progress = {
                "current_model": current_model,
                "models_done": models_done,
                "elapsed_seconds": round(elapsed_seconds, 1),
                "time_limit": time_limit,
                "percent": round(percent, 1) if percent is not None else None,
            }
            session.commit()
    except Exception:
        session.rollback()
    finally:
        session.close()


# A sample returns (current_model, models_done, percent_override) — any of
# the three may be None. Returning None entirely just skips that tick.
Sample = tuple[object, int, object] | None


class ProgressPoller:
    """Context manager: runs `sample_fn` on a background thread every
    `interval` seconds while a single blocking library call (H2O's
    aml.train, PyCaret's compare_models, TPOT's fit) executes on the main
    thread, writing each sample to Dataset.training_progress.

    With no `sample_fn` (the common case — PyCaret/TPOT expose no live
    introspection into a single blocking search call), falls back to a pure
    elapsed/time_limit estimate with current_model=None, same as
    write_progress's own default.

        with ProgressPoller(dataset_id, time_limit, sample_fn=...):
            blocking_library_call()
    """

    def __init__(
        self, dataset_id: str, time_limit: int | None,
        sample_fn: Callable[[], Sample] | None = None,
        interval: float = 2.0,
    ):
        self.dataset_id = dataset_id
        self.time_limit = time_limit
        self.sample_fn = sample_fn
        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._start_time = time.time()

    def __enter__(self):
        self._start_time = time.time()
        write_progress(self.dataset_id, None, 0, 0.0, self.time_limit, percent=0.0)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join(timeout=5)
        return False

    def _run(self):
        while not self._stop.wait(self.interval):
            self._tick()

    def _tick(self):
        elapsed = time.time() - self._start_time
        current_model, models_done, percent_override = None, 0, None
        if self.sample_fn:
            try:
                sample = self.sample_fn()
            except Exception:
                sample = None
            if sample:
                current_model, models_done, percent_override = sample
        percent = min(99.0, max(0.0, percent_override)) if percent_override is not None else None
        write_progress(self.dataset_id, current_model, models_done, elapsed, self.time_limit, percent=percent)
