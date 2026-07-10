from pydantic import BaseModel, field_validator
from typing import Any
from uuid import UUID
from datetime import datetime


class ProjectCreate(BaseModel):
    name: str
    description: str | None = None
    # Required, immutable after creation. Must be an available library in the
    # registry catalog (rejected otherwise).
    automl_library: str = "autogluon"

    @field_validator("automl_library")
    @classmethod
    def _validate_library(cls, v: str) -> str:
        from app.services.automl.registry import is_available, library_meta
        if not library_meta(v):
            raise ValueError(f"Unknown AutoML library '{v}'")
        if not is_available(v):
            raise ValueError(f"AutoML library '{v}' is not available yet")
        return v


class ProjectUpdate(BaseModel):
    # Deliberately no automl_library — the library is immutable after creation,
    # enforced here at the type level (the field simply cannot be sent).
    name: str
    description: str | None = None


class ProjectResponse(BaseModel):
    id: UUID
    name: str
    description: str | None
    automl_library: str = "autogluon"
    automl_library_version: str | None = None
    created_at: datetime
    updated_at: datetime
    training_in_progress: bool = False

    class Config:
        from_attributes = True


class DatasetResponse(BaseModel):
    id: UUID
    project_id: UUID
    filename: str
    file_size_bytes: int
    row_count: int | None
    column_count: int | None
    columns_meta: dict | None
    target_column: str | None
    problem_type: str | None
    status: str
    error_message: str | None = None
    eda_results: dict | None
    preprocessing_config: dict | None
    bias_report: dict | None = None
    excluded_features: list[str] | None = None
    timeseries_config: dict | None = None
    training_progress: dict | None = None
    created_at: datetime
    updated_at: datetime | None = None

    class Config:
        from_attributes = True


class DatasetPreview(BaseModel):
    columns: list[str]
    dtypes: dict[str, str]
    sample: list[dict[str, Any]]
    stats: dict[str, Any] | None


class EDAResult(BaseModel):
    missing_values: dict[str, int]
    data_types: dict[str, str]
    unique_counts: dict[str, int]
    numeric_stats: dict[str, dict] | None
    categorical_stats: dict[str, dict] | None
    correlations: dict[str, dict[str, float]] | None
    suggested_preprocessing: dict[str, list[str]]
    timeseries: dict | None = None


class PreprocessingConfig(BaseModel):
    dataset_id: UUID
    operations: dict[str, list[str]]


class ExcludedFeaturesUpdate(BaseModel):
    dataset_id: UUID
    excluded_features: list[str]


class TrainRequest(BaseModel):
    dataset_id: UUID
    target_column: str
    problem_type: str
    preprocessing_config: dict | None = None
    time_limit: int | None = 3600
    metric: str | None = "auto"
    presets: str | None = "medium_quality"
    hyperparameters: dict | None = None
    custom_config: dict | None = None
    notes: str | None = None
    tags: list[str] | None = None
    version: str | None = None
    drop_missing_target: bool = False


class ModelUpdate(BaseModel):
    notes: str | None = None
    tags: list[str] | None = None
    model_status: str | None = None


class ModelResponse(BaseModel):
    id: UUID
    project_id: UUID
    dataset_id: UUID
    model_name: str
    status: str
    model_status: str
    metrics: dict | None
    speed_metrics: dict | None
    leaderboard_rank: int | None
    training_time_seconds: float | None
    notes: str | None = None
    tags: list | None = None
    version: str | None = None
    created_at: datetime
    updated_at: datetime | None = None

    class Config:
        from_attributes = True


class LeaderboardEntry(BaseModel):
    model: ModelResponse
    metrics: dict
    speed: dict


class ChampionSelect(BaseModel):
    model_ids: list[UUID]


class TimeSeriesTrainRequest(BaseModel):
    dataset_id: UUID
    target_column: str
    timestamp_column: str
    item_id_column: str | None = None
    forecast_horizon: int = 7
    freq: str | None = None
    time_limit: int | None = 3600
    metric: str | None = "auto"
    presets: str | None = "medium_quality"
    notes: str | None = None
    tags: list[str] | None = None
    version: str | None = None


class CompareRequest(BaseModel):
    """A/B evaluation: score a challenger against the project's current
    champion (or best-ranked model, if none is set) on the same labeled
    dataset, and report which one actually performs better."""
    challenger_model_id: UUID
    source_dataset_id: UUID
    target_column: str | None = None


class PredictRequest(BaseModel):
    model_id: UUID
    data: list[dict[str, Any]]
    explain: bool = False


class ChampionPredictRequest(BaseModel):
    """No model_id — the API key's project resolves to whichever model is
    currently champion, so callers never have to track model identifiers."""
    data: list[dict[str, Any]]


class SourcePredictRequest(BaseModel):
    """Run a project model over an entire uploaded data source."""
    source_dataset_id: UUID
    model_id: UUID | None = None      # None -> best (lowest-ranked) project model
    target_column: str | None = None  # dropped from features if present


class PredictionResponse(BaseModel):
    id: UUID
    model_id: UUID
    input_data: dict
    prediction: dict
    prediction_probability: dict | None
    created_at: datetime

    class Config:
        from_attributes = True


class VoteCreate(BaseModel):
    prediction_id: UUID
    label: str


class ApiKeyCreate(BaseModel):
    name: str


class ApiKeyResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    key_prefix: str
    active: bool
    created_at: datetime
    updated_at: datetime | None = None
    last_used_at: datetime | None = None

    class Config:
        from_attributes = True


class ApiKeyFull(ApiKeyResponse):
    raw_key: str


class ScheduleCreate(BaseModel):
    dataset_id: UUID
    cron_expression: str
    target_column: str | None = None
    problem_type: str | None = None
    time_limit: int = 3600
    presets: str = "medium_quality"


class ScheduleUpdate(BaseModel):
    dataset_id: UUID
    cron_expression: str
    target_column: str | None = None
    problem_type: str | None = None
    time_limit: int = 3600
    presets: str = "medium_quality"


class ScheduleResponse(BaseModel):
    id: UUID
    project_id: UUID
    dataset_id: UUID
    cron_expression: str
    active: bool
    target_column: str | None
    problem_type: str | None
    time_limit: int
    presets: str
    last_run_at: datetime | None
    next_run_at: datetime | None
    created_at: datetime
    updated_at: datetime | None = None

    class Config:
        from_attributes = True


class DriftMetricResponse(BaseModel):
    id: UUID
    model_id: UUID
    metric_name: str
    metric_value: float
    drift_detected: bool
    details: dict | None
    created_at: datetime

    class Config:
        from_attributes = True
