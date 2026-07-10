import uuid
from datetime import datetime

from sqlalchemy import String, Text, Float, Integer, BigInteger, Boolean, DateTime, ForeignKey, JSON, Enum as SAEnum
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
import enum


class ProblemType(str, enum.Enum):
    classification = "classification"
    regression = "regression"


class DatasetStatus(str, enum.Enum):
    uploaded = "uploaded"
    processing = "processing"
    eda_complete = "eda_complete"
    preprocessed = "preprocessed"
    ready = "ready"


class TrainingStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class ModelStatus(str, enum.Enum):
    candidate = "candidate"
    champion = "champion"
    challenged = "challenged"


class VoteLabel(str, enum.Enum):
    correct = "correct"
    incorrect = "incorrect"


def utcnow():
    return datetime.utcnow()


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The AutoML engine for every model in this project — chosen once at
    # creation and immutable thereafter (drives which per-library worker queue
    # all training/inference routes to). Existing rows backfill to "autogluon".
    automl_library: Mapped[str] = mapped_column(String(50), default="autogluon", server_default="autogluon")
    automl_library_version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    datasets: Mapped[list["Dataset"]] = relationship(back_populates="project", cascade="all, delete-orphan")
    models: Mapped[list["ModelRecord"]] = relationship(back_populates="project", cascade="all, delete-orphan")


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("projects.id"))
    filename: Mapped[str] = mapped_column(String(500))
    file_path: Mapped[str] = mapped_column(String(1000))
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    row_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    column_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    columns_meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    target_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    problem_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default=DatasetStatus.uploaded.value)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    preprocessing_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    eda_results: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Per-column heuristic bias screening, computed alongside EDA (see
    # bias_service.py): protected-attribute name matches, underrepresented
    # subgroups, and outcome disparity once a target is known.
    bias_report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Columns the user has chosen to exclude from training (e.g. fields the
    # bias report flagged). Persists across sessions; snapshotted onto each
    # trained model so predictions stay consistent with what it was trained on.
    excluded_features: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # Time-series column mapping (problem_type == "timeseries"): timestamp
    # column, optional item_id column, forecast horizon, frequency. Set when
    # training starts; reused to rebuild the same TimeSeriesDataFrame later
    # when forecasting.
    timeseries_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Live progress while status == "processing" during training: current model
    # being fit, how many have finished, and a time-budget-based percent.
    # Populated by the AutoGluon adapter's TrainingProgressCallback; cleared
    # once the run finishes (success or failure). None the rest of the time.
    training_progress: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    project: Mapped["Project"] = relationship(back_populates="datasets")
    models: Mapped[list["ModelRecord"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")


class ModelRecord(Base):
    __tablename__ = "model_records"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("projects.id"))
    dataset_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("datasets.id"))
    model_name: Mapped[str] = mapped_column(String(255))
    model_path: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default=TrainingStatus.pending.value)
    model_status: Mapped[str] = mapped_column(String(50), default=ModelStatus.candidate.value)
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    speed_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    hyperparameters: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    leaderboard_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    training_time_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags: Mapped[list | None] = mapped_column(JSON, nullable=True)
    version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    project: Mapped["Project"] = relationship(back_populates="models")
    dataset: Mapped["Dataset"] = relationship(back_populates="models")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("model_records.id"))
    source_dataset_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("datasets.id"), nullable=True)
    input_data: Mapped[dict] = mapped_column(JSON)
    prediction: Mapped[dict] = mapped_column(JSON)
    prediction_probability: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    ground_truth: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    model: Mapped["ModelRecord"] = relationship()
    votes: Mapped[list["Vote"]] = relationship(back_populates="prediction", cascade="all, delete-orphan")


class BatchJobStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class PredictionJob(Base):
    __tablename__ = "prediction_jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"))
    source_dataset_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE"))
    model_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("model_records.id", ondelete="SET NULL"), nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    source_filename: Mapped[str | None] = mapped_column(String(500), nullable=True)
    target_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default=BatchJobStatus.pending.value)
    total_rows: Mapped[int] = mapped_column(Integer, default=0)
    processed_rows: Mapped[int] = mapped_column(Integer, default=0)
    result_path: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class Vote(Base):
    __tablename__ = "votes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prediction_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("predictions.id"))
    label: Mapped[str] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    prediction: Mapped["Prediction"] = relationship(back_populates="votes")


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("projects.id"))
    name: Mapped[str] = mapped_column(String(255))
    key_hash: Mapped[str] = mapped_column(String(255))
    key_prefix: Mapped[str] = mapped_column(String(10))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    project: Mapped["Project"] = relationship()


class TrainingSchedule(Base):
    __tablename__ = "training_schedules"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("projects.id"))
    dataset_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("datasets.id"))
    cron_expression: Mapped[str] = mapped_column(String(100))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    target_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    problem_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    time_limit: Mapped[int] = mapped_column(Integer, default=3600)
    presets: Mapped[str] = mapped_column(String(50), default="medium_quality")
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    next_run_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    project: Mapped["Project"] = relationship()
    dataset: Mapped["Dataset"] = relationship()


class DriftMetric(Base):
    __tablename__ = "drift_metrics"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("model_records.id"))
    metric_name: Mapped[str] = mapped_column(String(255))
    metric_value: Mapped[float] = mapped_column(Float)
    drift_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    details: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    model: Mapped["ModelRecord"] = relationship()


class DriftReport(Base):
    __tablename__ = "drift_reports"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("projects.id"))
    model_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), ForeignKey("model_records.id"), nullable=True)
    # Reference = the model's training dataset; Production = uploaded file or another dataset.
    reference_dataset_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    reference_dataset_name: Mapped[str | None] = mapped_column(String(500), nullable=True)
    production_dataset_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    production_dataset_name: Mapped[str | None] = mapped_column(String(500), nullable=True)
    total_features: Mapped[int] = mapped_column(Integer, default=0)
    drifted_features: Mapped[int] = mapped_column(Integer, default=0)
    drift_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    details: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    model: Mapped["ModelRecord"] = relationship()
