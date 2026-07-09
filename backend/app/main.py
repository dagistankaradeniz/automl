import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import init_db
from app.routers import projects, datasets, eda, training, predictions, drift, api_keys, schedules, timeseries


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.model_dir).mkdir(parents=True, exist_ok=True)
    await init_db()
    yield


app = FastAPI(
    title="AutoML Platform",
    version="1.0.0",
    lifespan=lifespan,
)

_allow_all = settings.cors_origin_list == ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    # Credentialed requests cannot use a wildcard origin per the CORS spec.
    allow_credentials=not _allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projects.router)
app.include_router(datasets.router)
app.include_router(eda.router)
app.include_router(training.router)
app.include_router(predictions.router)
app.include_router(drift.router)
app.include_router(api_keys.router)
app.include_router(schedules.router)
app.include_router(timeseries.router)


@app.get("/api/health")
async def health():
    return {"status": "ok"}
