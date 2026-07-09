"""add updated_at to every table that records user actions

Every table already had created_at; this adds an auto-updating updated_at so we
can tell when a record last changed (status flips, edits, votes, re-runs, …).
Existing rows are backfilled so updated_at starts equal to created_at.

Revision ID: 0007_updated_at_all_tables
Revises: 0006_prediction_jobs
Create Date: 2026-07-08
"""
from alembic import op
import sqlalchemy as sa

revision = "0007_updated_at_all_tables"
down_revision = "0006_prediction_jobs"
branch_labels = None
depends_on = None

# Tables that had created_at but no updated_at (projects & prediction_jobs
# already have it).
_TABLES = [
    "datasets",
    "model_records",
    "predictions",
    "votes",
    "api_keys",
    "training_schedules",
    "drift_metrics",
    "drift_reports",
]


def upgrade() -> None:
    for table in _TABLES:
        op.add_column(table, sa.Column("updated_at", sa.DateTime(), nullable=True))
        # Backfill existing rows so updated_at reflects at least the creation time.
        op.execute(f"UPDATE {table} SET updated_at = created_at WHERE updated_at IS NULL")


def downgrade() -> None:
    for table in _TABLES:
        op.drop_column(table, "updated_at")
