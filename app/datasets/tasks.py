"""Background work for datasets: importing an upload and computing the overview analysis."""

import uuid
from pathlib import Path

from app.analysis import insights
from app.core.celery_app import celery
from app.core.i18n import current_language
from app.core.storage import dataset_path
from app.datasets.cleaning import clean_frame, read_table, sheet_names
from app.datasets.loader import load_typed


@celery.task(name="datasets.import_upload")
def import_upload(path: str, sheet: str | None, language: str) -> dict:
    """Read an uploaded file, clean it and store it as Parquet.

    Returns {"sheets": [...]} when the workbook has several sheets and none was chosen yet,
    {"error": key} when the file cannot be used, or the metadata of the stored dataset.
    """
    current_language.set(language)
    source = Path(path)
    try:
        sheets = sheet_names(source)
        if sheet is None and len(sheets) > 1:
            return {"sheets": sheets}
        frame = clean_frame(read_table(source, sheet))
    except Exception:                                      # unreadable or corrupt file
        return {"error": "app.readError"}
    if frame.shape[0] < 2 or frame.shape[1] == 0:
        return {"error": "app.emptyFile"}

    storage_key = uuid.uuid4().hex
    frame.to_parquet(dataset_path(storage_key), index=False)
    source.unlink(missing_ok=True)
    return {
        "storage_key": storage_key, "rows": int(frame.shape[0]), "columns": int(frame.shape[1]),
        "sheet": sheet or (sheets[0] if sheets else ""),
    }


@celery.task(name="datasets.analyze_overview")
def analyze_overview(ref: dict, language: str) -> bool:
    """Everything the overview shows (quality notes, standout relationships, suggested models), cached in Redis."""
    current_language.set(language)
    insights.overview(load_typed(**ref))
    return True
