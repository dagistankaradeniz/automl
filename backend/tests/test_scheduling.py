from datetime import datetime

from app.tasks import _compute_next_run


def test_compute_next_run_hourly():
    base = datetime(2026, 7, 7, 10, 30, 0)
    nxt = _compute_next_run("0 * * * *", base)
    assert nxt == datetime(2026, 7, 7, 11, 0, 0)


def test_compute_next_run_daily_midnight():
    base = datetime(2026, 7, 7, 10, 30, 0)
    nxt = _compute_next_run("0 0 * * *", base)
    assert nxt == datetime(2026, 7, 8, 0, 0, 0)


def test_compute_next_run_invalid_returns_none():
    assert _compute_next_run("not a cron", datetime(2026, 7, 7)) is None
