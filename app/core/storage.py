"""Where dataset files live: one Parquet file per dataset on the shared data volume."""

import uuid
from pathlib import Path

from app.core.config import settings


def uploads_dir() -> Path:
    path = settings.DATA_DIR / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def datasets_dir() -> Path:
    path = settings.DATA_DIR / "datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_upload_path(suffix: str) -> Path:
    return uploads_dir() / f"{uuid.uuid4().hex}{suffix}"


def dataset_path(storage_key: str) -> Path:
    return datasets_dir() / f"{storage_key}.parquet"
