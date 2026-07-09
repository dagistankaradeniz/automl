"""batch prediction jobs table

Revision ID: 0006_prediction_jobs
Revises: 0005_prediction_source_dataset
Create Date: 2026-07-08
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision = "0006_prediction_jobs"
down_revision = "0005_prediction_source_dataset"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "prediction_jobs",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("project_id", UUID(as_uuid=True), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_dataset_id", UUID(as_uuid=True), sa.ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_id", UUID(as_uuid=True), sa.ForeignKey("model_records.id", ondelete="SET NULL"), nullable=True),
        sa.Column("model_name", sa.String(length=255), nullable=True),
        sa.Column("source_filename", sa.String(length=500), nullable=True),
        sa.Column("target_column", sa.String(length=255), nullable=True),
        sa.Column("status", sa.String(length=50), nullable=False, server_default="pending"),
        sa.Column("total_rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("processed_rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("result_path", sa.String(length=1000), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_prediction_jobs_project_id", "prediction_jobs", ["project_id"])


def downgrade() -> None:
    op.drop_index("ix_prediction_jobs_project_id", table_name="prediction_jobs")
    op.drop_table("prediction_jobs")
