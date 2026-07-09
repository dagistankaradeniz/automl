from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://automl:automl_secret@localhost:5432/automl"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    upload_dir: str = "./data/uploads"
    model_dir: str = "./data/models"
    secret_key: str = "change-me-in-production"
    # Comma-separated list of allowed browser origins for CORS. "*" allows all
    # (only sensible when credentials are not required).
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def batch_results_dir(self) -> str:
        # Sits next to model_dir on the shared data volume (e.g. /data/batch_results).
        from pathlib import Path
        return str(Path(self.model_dir).parent / "batch_results")

    class Config:
        env_file = ".env"


settings = Settings()
