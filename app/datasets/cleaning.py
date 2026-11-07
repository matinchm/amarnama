"""Reading spreadsheets with pandas and turning them into clean, Parquet-safe frames."""

from pathlib import Path

import pandas as pd

from app.core.i18n import t

EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls", ".ods"}
SUPPORTED_SUFFIXES = EXCEL_SUFFIXES | {".csv"}
_ENGINES = {".xlsx": "openpyxl", ".xlsm": "openpyxl", ".xls": "xlrd", ".ods": "odf"}


def sheet_names(path: Path) -> list[str]:
    if path.suffix.lower() == ".csv":
        return []
    return pd.ExcelFile(path, engine=_ENGINES[path.suffix.lower()]).sheet_names


def read_table(path: Path, sheet: str | None = None) -> pd.DataFrame:
    """Raw cells as pandas reads them; the first row is the header."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=object, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
    return pd.read_excel(path, sheet_name=sheet or 0, engine=_ENGINES[suffix], dtype=object)


def _clean_headers(columns: list[object]) -> list[str]:
    """Blank headers get a default name; duplicates get a numeric suffix."""
    seen: dict[str, int] = {}
    names = []
    for i, header in enumerate(columns, start=1):
        text = "" if header is None or str(header).startswith("Unnamed:") else str(header).strip()
        name = text or t("data.defaultColumn", i=i)
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return names


def _clean_column(series: pd.Series) -> pd.Series:
    """Parquet needs one type per column: keep real datetimes and numbers, store everything else as text.
    Type detection (typing.py) later decides what the text means."""
    values = series.dropna()
    if values.empty:
        return series.astype(object)
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind in ("datetime", "datetime64"):
        return pd.to_datetime(series, errors="coerce")
    if kind in ("integer", "floating", "mixed-integer-float"):     # bools are "boolean": kept as text
        return pd.to_numeric(series, errors="coerce")
    return series.astype(str).str.strip().astype(object).where(series.notna(), None)


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = _clean_headers(list(frame.columns))
    frame = frame.dropna(how="all")                                   # blank rows
    frame = frame.loc[:, [c for c in frame.columns if frame[c].notna().any()]]   # empty columns
    for column in frame.columns:
        frame[column] = _clean_column(frame[column])
    return frame.reset_index(drop=True)
