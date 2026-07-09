"""add ON DELETE CASCADE to all project/model foreign keys

Deleting a project used to fail with a ForeignKeyViolation whenever it had any
api_keys, predictions, votes, schedules, or drift rows, because those FKs were
NO ACTION. Recreate every FK in the project -> dataset -> model -> prediction ->
vote tree (plus api_keys / schedules / drift) with ON DELETE CASCADE so a delete
cascades cleanly at the database level.

Revision ID: 0004_fk_ondelete_cascade
Revises: 0003_dataset_error_message
Create Date: 2026-07-08
"""
from alembic import op

revision = "0004_fk_ondelete_cascade"
down_revision = "0003_dataset_error_message"
branch_labels = None
depends_on = None


# (constraint_name, child_table, [local_cols], parent_table, [remote_cols])
_FKS = [
    ("datasets_project_id_fkey", "datasets", ["project_id"], "projects", ["id"]),
    ("api_keys_project_id_fkey", "api_keys", ["project_id"], "projects", ["id"]),
    ("training_schedules_project_id_fkey", "training_schedules", ["project_id"], "projects", ["id"]),
    ("training_schedules_dataset_id_fkey", "training_schedules", ["dataset_id"], "datasets", ["id"]),
    ("model_records_project_id_fkey", "model_records", ["project_id"], "projects", ["id"]),
    ("model_records_dataset_id_fkey", "model_records", ["dataset_id"], "datasets", ["id"]),
    ("predictions_model_id_fkey", "predictions", ["model_id"], "model_records", ["id"]),
    ("votes_prediction_id_fkey", "votes", ["prediction_id"], "predictions", ["id"]),
    ("drift_metrics_model_id_fkey", "drift_metrics", ["model_id"], "model_records", ["id"]),
    ("drift_reports_model_id_fkey", "drift_reports", ["model_id"], "model_records", ["id"]),
    ("drift_reports_project_id_fkey", "drift_reports", ["project_id"], "projects", ["id"]),
]


def upgrade() -> None:
    for name, child, local, parent, remote in _FKS:
        op.drop_constraint(name, child, type_="foreignkey")
        op.create_foreign_key(name, child, parent, local, remote, ondelete="CASCADE")


def downgrade() -> None:
    for name, child, local, parent, remote in _FKS:
        op.drop_constraint(name, child, type_="foreignkey")
        op.create_foreign_key(name, child, parent, local, remote)
