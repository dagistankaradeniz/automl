"""add training_progress to datasets

Live progress snapshot (current model, models done, elapsed vs time budget,
percent) written by TrainingProgressCallback while a training run is in
flight, so the UI can show real progress instead of a bare spinner.

Revision ID: 0008_dataset_training_progress
Revises: 0007_updated_at_all_tables
Create Date: 2026-07-09
"""
from alembic import op
import sqlalchemy as sa

revision = "0008_dataset_training_progress"
down_revision = "0007_updated_at_all_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("datasets", sa.Column("training_progress", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("datasets", "training_progress")
