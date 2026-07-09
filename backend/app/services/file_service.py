import os
import shutil
import uuid
from pathlib import Path

import aiofiles
import pandas as pd
from fastapi import UploadFile

from app.config import settings


ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

# Missing-value sentinels beyond pandas' defaults. "?" is the classic UCI
# marker; left as a literal string it forces otherwise-numeric columns to
# `object` dtype, which makes every AutoGluon model fail ("bad pandas dtypes")
# and can leave un-parseable values like "?" in a regression target.
EXTRA_NA_VALUES = ["?", "??"]


async def save_upload(file: UploadFile) -> tuple[str, str, int]:
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")

    file_id = str(uuid.uuid4())
    safe_name = f"{file_id}{ext}"
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / safe_name

    file_size = 0
    async with aiofiles.open(file_path, "wb") as f:
        while chunk := await file.read(64 * 1024 * 1024):
            file_size += len(chunk)
            await f.write(chunk)

    return file_id, str(file_path), file_size


def preview_data(file_path: str, nrows: int = 100) -> pd.DataFrame:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(file_path, nrows=nrows, na_values=EXTRA_NA_VALUES)
    else:
        df = pd.read_excel(file_path, nrows=nrows, na_values=EXTRA_NA_VALUES)
    return df


def load_full_data(file_path: str) -> pd.DataFrame:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(file_path, low_memory=False, na_values=EXTRA_NA_VALUES)
    else:
        return pd.read_excel(file_path, na_values=EXTRA_NA_VALUES)


def delete_dataset_artifacts(dataset_id, file_path: str | None) -> None:
    """Remove on-disk files left behind when a dataset is deleted.

    Cleans up the dataset's model directory (``model_dir/<dataset_id>/`` holding
    every training run's saved predictor) and its uploaded source file. Both are
    orphaned once the DB rows are gone. Best-effort: never raises.
    """
    model_dir = Path(settings.model_dir) / str(dataset_id)
    shutil.rmtree(model_dir, ignore_errors=True)

    batch_dir = Path(settings.batch_results_dir) / str(dataset_id)
    shutil.rmtree(batch_dir, ignore_errors=True)

    if file_path:
        try:
            os.remove(file_path)
        except OSError:
            pass
