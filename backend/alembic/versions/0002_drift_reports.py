"""drift reports table

Revision ID: 0002_drift_reports
Revises: 0001_initial
Create Date: 2026-07-07
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision = "0002_drift_reports"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "drift_reports",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("project_id", UUID(as_uuid=True), sa.ForeignKey("projects.id"), nullable=False),
        sa.Column("model_id", UUID(as_uuid=True), sa.ForeignKey("model_records.id"), nullable=True),
        sa.Column("reference_dataset_id", UUID(as_uuid=True), nullable=True),
        sa.Column("reference_dataset_name", sa.String(length=500), nullable=True),
        sa.Column("production_dataset_id", UUID(as_uuid=True), nullable=True),
        sa.Column("production_dataset_name", sa.String(length=500), nullable=True),
        sa.Column("total_features", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("drifted_features", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("drift_detected", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("details", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_drift_reports_project_id", "drift_reports", ["project_id"])


def downgrade() -> None:
    op.drop_index("ix_drift_reports_project_id", table_name="drift_reports")
    op.drop_table("drift_reports")
