"""track the source dataset a prediction run was executed against

Revision ID: 0005_prediction_source_dataset
Revises: 0004_fk_ondelete_cascade
Create Date: 2026-07-08
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision = "0005_prediction_source_dataset"
down_revision = "0004_fk_ondelete_cascade"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "predictions",
        sa.Column(
            "source_dataset_id",
            UUID(as_uuid=True),
            sa.ForeignKey("datasets.id", ondelete="CASCADE"),
            nullable=True,
        ),
    )
    op.create_index("ix_predictions_source_dataset_id", "predictions", ["source_dataset_id"])


def downgrade() -> None:
    op.drop_index("ix_predictions_source_dataset_id", table_name="predictions")
    op.drop_column("predictions", "source_dataset_id")
