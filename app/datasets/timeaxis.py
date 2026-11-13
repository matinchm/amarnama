"""The time axis of a dataset: one sortable number per row from a numeric, date or Jalali-date column.

Accepted cells: numbers (years, period indices), real dates, and text dates `1402/03/15`, `1402-03`, `2023-03-21`,
`15/03/1402`, with Persian or Arabic digits. A four-digit year between 1200 and 1500 is read as Jalali (Solar Hijri) and
converted to the Gregorian calendar, so Jalali and Gregorian dates sort correctly; a bare number is used as it is.
The result is a float array (NaN where the cell is missing or unreadable) in which larger means later."""

import re
from datetime import date

import numpy as np
import pandas as pd

from app.datasets.typing import TypedDataset

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_PARTS = re.compile(r"^\s*(\d{1,4})\s*[-/.]\s*(\d{1,2})(?:\s*[-/.]\s*(\d{1,4}))?\s*$")
JALALI_YEARS = range(1200, 1501)


def jalali_to_gregorian(jy: int, jm: int, jd: int) -> tuple[int, int, int]:
    """Solar Hijri → Gregorian (the standard arithmetic algorithm, exact for 1178–1633 SH)."""
    jy += 1595
    days = -355668 + 365 * jy + (jy // 33) * 8 + ((jy % 33) + 3) // 4 + jd + ((jm - 1) * 31 if jm < 7 else (jm - 7) * 30 + 186)
    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    leap = (gy % 4 == 0 and gy % 100 != 0) or gy % 400 == 0
    lengths = [0, 31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    gm = 0
    while gm < 13 and gd > lengths[gm]:
        gd -= lengths[gm]
        gm += 1
    return gy, gm, gd


def _parse_text(text: str) -> float:
    """Days since year 1 for a text date, or NaN."""
    match = _PARTS.match(text.translate(_DIGITS))
    if not match:
        return np.nan
    a, b, c = match.group(1), int(match.group(2)), match.group(3)
    first = int(a)
    if c is None:                                         # year-month: the first day of the month
        year, month, day = first, b, 1
    elif len(a) == 4 or first > 31:                       # year first
        year, month, day = first, b, int(c)
    elif len(c) == 4 or int(c) > 31:                      # day first
        year, month, day = int(c), b, first
    else:
        return np.nan
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return np.nan
    try:
        if year in JALALI_YEARS:
            year, month, day = jalali_to_gregorian(year, month, day)
        return float(date(year, month, day).toordinal())
    except ValueError:
        return np.nan


def time_values(ds: TypedDataset, name: str | None) -> np.ndarray | None:
    """Sortable time numbers for column `name` (None when there is no such column or it is not a time-like column)."""
    if not name:
        return None
    column = ds.column(name)
    if column is None:
        return None
    if column.type in ("numeric", "ordinal", "id") and name in ds.numeric:      # a year column is often typed "id" (unique, sequential)
        return np.asarray(ds.numeric[name], dtype=float)
    if column.type == "date":
        numbers = ds.numeric.get(name)
        if numbers is not None and np.isfinite(numbers).any():
            return np.asarray(numbers, dtype=float)       # real timestamps (milliseconds)
        series = ds.frame[name]
        uniques, codes = np.unique(series.astype(str).to_numpy(), return_inverse=True)
        parsed = np.array([_parse_text(u) for u in uniques])
        values = parsed[codes]
        values[pd.isna(series).to_numpy()] = np.nan
        return values
    return None


def is_time_like(column) -> bool:
    return column.type in ("numeric", "ordinal", "date", "id")
