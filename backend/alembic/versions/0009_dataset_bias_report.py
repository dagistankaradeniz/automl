"""add bias_report and excluded_features to datasets

bias_report: per-column heuristic bias screening computed alongside EDA
(protected-attribute name matches, underrepresented subgroups, outcome
disparity once a target is known).

excluded_features: columns the user has chosen to exclude from training
(e.g. fields the bias report flagged). Persists across sessions.

Revision ID: 0009_dataset_bias_report
Revises: 0008_dataset_training_progress
Create Date: 2026-07-09
"""
from alembic import op
import sqlalchemy as sa

revision = "0009_dataset_bias_report"
down_revision = "0008_dataset_training_progress"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("datasets", sa.Column("bias_report", sa.JSON(), nullable=True))
    op.add_column("datasets", sa.Column("excluded_features", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("datasets", "excluded_features")
    op.drop_column("datasets", "bias_report")
