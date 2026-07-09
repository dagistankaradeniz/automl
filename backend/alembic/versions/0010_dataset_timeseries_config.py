"""add timeseries_config to datasets

Column mapping for time-series training: timestamp column, optional item_id
column (single-series datasets get a synthesized constant id), forecast
horizon, and frequency. Set once training starts; used again later to
rebuild the same TimeSeriesDataFrame when forecasting.

Revision ID: 0010_dataset_timeseries_config
Revises: 0009_dataset_bias_report
Create Date: 2026-07-09
"""
from alembic import op
import sqlalchemy as sa

revision = "0010_dataset_timeseries_config"
down_revision = "0009_dataset_bias_report"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("datasets", sa.Column("timeseries_config", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("datasets", "timeseries_config")
