"""Dataset rules: importing, the sample dataset, type corrections and deletion."""

import uuid
from pathlib import Path

from celery.result import AsyncResult
from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.celery_app import celery
from app.core.config import settings
from app.core.exceptions import NotFoundError, ValidationError
from app.core.i18n import t
from app.core.storage import dataset_path, new_upload_path
from app.datasets.cleaning import SUPPORTED_SUFFIXES
from app.datasets.models import Dataset
from app.datasets.repository import DatasetRepository
from app.datasets.sample import sample_frame
from app.datasets.tasks import analyze_overview, import_upload
from app.datasets.typing import TYPE_OVERRIDES
from app.datasets.loader import dataset_ref
from app.projects.models import Project
from app.users.models import User

_CHUNK = 1 << 20


async def get_dataset(*, session: AsyncSession, owner: User, dataset_id: uuid.UUID) -> Dataset:
    dataset = await DatasetRepository(session).get_for_owner(dataset_id, owner.id)
    if dataset is None:
        raise NotFoundError("datasets.notFound")
    return dataset


async def recent_datasets(*, session: AsyncSession, owner: User) -> list[Dataset]:
    return await DatasetRepository(session).recent_for_owner(owner.id)


async def save_upload(file: UploadFile) -> Path:
    """Stream the upload to disk (with a size limit) and return its path."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValidationError("app.readError")
    path = new_upload_path(suffix)
    limit = settings.MAX_UPLOAD_MB * _CHUNK
    written = 0
    with path.open("wb") as out:
        while chunk := await file.read(_CHUNK):
            written += len(chunk)
            if written > limit:
                out.close()
                path.unlink(missing_ok=True)
                raise ValidationError("datasets.tooLarge", mb=settings.MAX_UPLOAD_MB)
            out.write(chunk)
    return path


def start_import(*, path: Path, sheet: str | None, language: str) -> str:
    return import_upload.delay(str(path), sheet, language).id


def import_status(task_id: str) -> tuple[str, dict | None]:
    """('pending' | 'done' | 'failed', result)."""
    result = AsyncResult(task_id, app=celery)
    if not result.ready():
        return "pending", None
    if result.failed():
        return "failed", {"error": "app.readError"}
    return "done", result.result


async def finish_import(*, session: AsyncSession, project: Project, meta: dict, filename: str) -> Dataset:
    """Create the dataset row for a finished import (idempotent: polling twice creates one row)."""
    repo = DatasetRepository(session)
    existing = await repo.get_by_storage_key(meta["storage_key"])
    if existing:
        return existing
    name = Path(filename).stem + (f" — {meta['sheet']}" if meta.get("sheet") else "")
    return await repo.add(Dataset(
        project_id=project.id, name=name[:255], original_filename=filename[:255], sheet_name=meta.get("sheet", "")[:255],
        row_count=meta["rows"], column_count=meta["columns"], storage_key=meta["storage_key"],
    ))


async def create_sample_dataset(*, session: AsyncSession, project: Project, language: str) -> Dataset:
    frame = sample_frame(language)
    storage_key = uuid.uuid4().hex
    frame.to_parquet(dataset_path(storage_key), index=False)
    return await DatasetRepository(session).add(Dataset(
        project_id=project.id, name=t("app.sampleName"), original_filename="", row_count=len(frame),
        column_count=frame.shape[1], storage_key=storage_key, is_sample=True,
    ))


def start_overview(dataset: Dataset, language: str) -> str:
    return analyze_overview.delay(dataset_ref(dataset), language).id


async def set_column_type(*, session: AsyncSession, dataset: Dataset, column: str, forced: str) -> Dataset:
    if forced not in TYPE_OVERRIDES:
        raise ValidationError("err.generic")
    types = dict((dataset.overrides or {}).get("types", {}))
    if forced == "auto":
        types.pop(column, None)
    else:
        types[column] = forced
    return await _update_overrides(session=session, dataset=dataset, types=types)


async def set_positive_level(*, session: AsyncSession, dataset: Dataset, column: str, level: str) -> Dataset:
    positive = dict((dataset.overrides or {}).get("positive", {}))
    positive[column] = level
    return await _update_overrides(session=session, dataset=dataset, positive=positive)


async def _update_overrides(*, session: AsyncSession, dataset: Dataset, types: dict | None = None, positive: dict | None = None) -> Dataset:
    overrides = dict(dataset.overrides or {})
    if types is not None:
        overrides["types"] = types
    if positive is not None:
        overrides["positive"] = positive
    dataset.overrides = overrides               # reassign so SQLAlchemy sees the JSON change
    dataset.version += 1
    await session.flush()
    return dataset


def remove_dataset_file(dataset: Dataset) -> None:
    dataset_path(dataset.storage_key).unlink(missing_ok=True)


async def delete_dataset(*, session: AsyncSession, dataset: Dataset) -> None:
    remove_dataset_file(dataset)
    await DatasetRepository(session).delete(dataset)
