"""add automl_library to projects

The AutoML engine (AutoGluon, H2O, TPOT, FLAML, PyCaret) is chosen once when a
project is created and is immutable afterward. It determines which per-library
Celery worker queue all of the project's training/inference routes to.
Existing projects backfill to "autogluon" via the server_default.

Revision ID: 0011_project_automl_library
Revises: 0010_dataset_timeseries_config
Create Date: 2026-07-10
"""
from alembic import op
import sqlalchemy as sa

revision = "0011_project_automl_library"
down_revision = "0010_dataset_timeseries_config"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "projects",
        sa.Column("automl_library", sa.String(length=50), nullable=False, server_default="autogluon"),
    )
    op.add_column(
        "projects",
        sa.Column("automl_library_version", sa.String(length=50), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("projects", "automl_library_version")
    op.drop_column("projects", "automl_library")
