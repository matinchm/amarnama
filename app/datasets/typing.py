"""Automatic variable typing.

Every column becomes one of: numeric, ordinal, binary, categorical, date, id, text, constant, empty.
The typed dataset exposes two parallel views per column:
  numeric[name]     float array (NaN = missing) for numeric, ordinal, binary (0/1) and date columns
  categories[name]  object array of strings (None = missing) for binary, categorical and ordinal columns
`levels` lists category labels; for binary columns it is [reference, positive].
"""

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

USABLE_TYPES = ("numeric", "ordinal", "binary", "categorical")
TYPE_OVERRIDES = ("auto", "numeric", "ordinal", "categorical", "ignore")

_MISSING = {"", "na", "n/a", "nan", "null", "none", "-", "—", "#n/a", "نامشخص"}
_ID_NAME = re.compile(r"(^|[\s_\-.])(id|code|no|num|number|index|ردیف|کد|شماره|شناسه)($|[\s_\-.])|^(id|کد)", re.I)
_TIME_NAME = re.compile(r"(^|[\s_\-.])(year|yr|period|quarter|month|time|trend|t|سال|ماه|فصل|دوره|روند|زمان)($|[\s_\-.\d])", re.I)
_KEY_NAME = re.compile(r"(^|[_\-.\s])(id|key|pkey|uid|code|کد|شناسه)$|^(id|key|pkey)[_\-.\s\d]", re.I)
_DATE_TEXT = re.compile(r"^(\d{2,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}[-/.]\d{1,2})$")
_YES = re.compile(r"^(بله|آری|دارد|مثبت|yes|y|true|positive)$", re.I)
_THOUSANDS = re.compile(r"^[-+]?\d{1,3}(,\d{3})+(\.\d+)?$")
_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$", re.I)
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬،", "01234567890123456789.,,")

MAX_ORDINAL_LEVELS = 7
MAX_CATEGORY_LEVELS = 40
MIN_ROWS_FOR_ID = 10


@dataclass
class ColumnInfo:
    name: str
    type: str
    forced: str = "auto"
    n: int = 0
    n_missing: int = 0
    n_unique: int = 0
    levels: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.type in USABLE_TYPES

    @property
    def is_numeric(self) -> bool:
        return self.type in ("numeric", "ordinal")

    @property
    def is_categorical(self) -> bool:
        return self.type in ("binary", "categorical")


@dataclass
class TypedDataset:
    """A dataset ready for analysis. `version` changes whenever the user corrects a type."""

    dataset_id: str
    version: int
    name: str
    is_sample: bool
    frame: pd.DataFrame
    columns: list[ColumnInfo]
    numeric: dict[str, np.ndarray]
    categories: dict[str, np.ndarray]
    memo: dict = field(default_factory=dict)      # per-process results (pair tests) for this version

    @property
    def row_count(self) -> int:
        return len(self.frame)

    @property
    def cache_id(self) -> tuple[str, int]:
        return (self.dataset_id, self.version)

    def column(self, name: str | None) -> ColumnInfo | None:
        return next((c for c in self.columns if c.name == name), None)

    def usable_columns(self) -> list[ColumnInfo]:
        return [c for c in self.columns if c.usable]


# ---------- cell parsing ----------

def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, pd.Timestamp | np.datetime64) and pd.isna(value):
        return True
    return isinstance(value, str) and value.strip().lower() in _MISSING


def _parse_number(value: object) -> float:
    if isinstance(value, bool):
        return np.nan
    if isinstance(value, int | float | np.integer | np.floating):
        return float(value)
    text = str(value).strip().translate(_DIGITS)
    if _THOUSANDS.match(text):
        text = text.replace(",", "")
    return float(text) if _NUMBER.match(text) else np.nan


# ---------- builders ----------
# Cells are parsed once per distinct value (pd.factorize), not once per row: a 30-level column of a million rows
# costs 30 parses. Numeric columns skip parsing entirely.

def _parse_cells(uniques, is_datetime: bool):
    """Per distinct value: (missing, number, text, is_number, is_date) arrays, as the per-cell rules define them."""
    m = len(uniques)
    if is_datetime:
        index = pd.DatetimeIndex(uniques)
        return (np.zeros(m, bool), index.as_unit("ns").asi8 / 1e6, np.asarray(index.strftime("%Y-%m-%d"), dtype=object),
                np.zeros(m, bool), np.ones(m, bool))
    values = np.asarray(uniques, dtype=object)
    if all(isinstance(v, str) for v in values):          # the usual case after cleaning (and every CSV column)
        text = pd.Series(values, dtype=object).str.strip()
        missing = text.str.lower().isin(_MISSING).to_numpy()
        digits = text.str.translate(_DIGITS)
        plain = digits.where(~digits.str.match(_THOUSANDS), digits.str.replace(",", "", regex=False))
        is_number = plain.str.match(_NUMBER).to_numpy() & ~missing
        number = np.full(m, np.nan)
        number[is_number] = plain[is_number].astype(float).to_numpy()
        is_date = ~is_number & ~missing & digits.str.match(_DATE_TEXT).to_numpy()
        return missing, number, text.to_numpy(dtype=object), is_number, is_date
    missing, is_number, is_date = np.zeros(m, bool), np.zeros(m, bool), np.zeros(m, bool)
    number, texts = np.full(m, np.nan), np.empty(m, dtype=object)
    for i, value in enumerate(values):                   # mixed cells (frames that skipped cleaning)
        if _is_missing(value):
            missing[i] = True
        elif isinstance(value, pd.Timestamp):
            is_date[i], number[i], texts[i] = True, value.value / 1e6, value.strftime("%Y-%m-%d")
        else:
            texts[i] = str(value).strip()
            number[i] = _parse_number(value)
            if not np.isnan(number[i]):
                is_number[i] = True
            elif _DATE_TEXT.match(texts[i].translate(_DIGITS)):
                is_date[i] = True
    return missing, number, texts, is_number, is_date


def build_column(name: str, series: pd.Series, forced: str = "auto", positive: str | None = None):
    """Type one column. Returns (ColumnInfo, numeric array or None, category array or None)."""
    n = len(series)
    info = ColumnInfo(name=name, type="empty", forced=forced, n=n)
    numeric_dtype = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if numeric_dtype and forced != "categorical":         # numbers need no parsing
        nums = series.to_numpy(dtype=float, na_value=np.nan)
        filled = int(np.count_nonzero(~np.isnan(nums)))
        info.n_missing = n - filled
        if not filled:
            return info, None, None
        if forced == "ignore":
            info.type = "id"
            return info, nums, None
        return _numeric_family(info, nums, "n" if forced == "auto" else forced, positive)

    codes, uniques = pd.factorize(series, use_na_sentinel=True)
    if series.dtype == object and not all(isinstance(v, str) for v in uniques):
        # mixed cells (frames that skipped cleaning): factorize would merge 1, 1.0 and True, which parse differently
        codes, keyed = pd.factorize(pd.Series([(type(v), v) for v in series.tolist()], dtype=object))
        uniques = np.array([value for _, value in keyed], dtype=object)
    missing, number, text, is_number, is_date = _parse_cells(uniques, pd.api.types.is_datetime64_any_dtype(series))
    present = codes >= 0
    idx = np.where(present, codes, 0)
    valid = present & ~missing[idx] if len(uniques) else present
    per_value = np.bincount(codes[present], minlength=len(uniques))
    used = (per_value > 0) & ~missing
    filled = int(per_value[used].sum())
    numeric_count = int(per_value[used & is_number].sum())
    date_count = int(per_value[used & is_date].sum())
    nums = np.where(valid & (is_number | is_date)[idx], number[idx], np.nan) if len(uniques) else np.full(n, np.nan)

    info.n_missing = n - filled
    if not filled:
        return info, None, None

    mode = forced if forced != "auto" else ("date" if date_count / filled > 0.9 else "n" if numeric_count / filled >= 0.95 else "c")
    if mode == "ignore":
        info.type = "id"
        return info, nums, None
    if mode == "date":
        info.type = "date"
        info.n_unique = len({t for t in text[used] if t})
        return info, nums, None
    if mode in ("n", "numeric", "ordinal"):
        return _numeric_family(info, nums, mode, positive)
    texts = np.where(valid, text[idx], None)
    counts: dict[str, int] = {}
    for t, c in zip(text[used], per_value[used], strict=True):   # first-appearance order: it breaks ties between levels
        counts[t] = counts.get(t, 0) + int(c)
    return _categorical(info, texts, counts, mode, filled, positive)


def _labels_and_counts(nums: np.ndarray, unique: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Text label per row (None = missing) and the count of each label, for a column with few distinct numbers."""
    labels = np.array([_label(u) for u in unique], dtype=object)
    present = ~np.isnan(nums)
    position = np.searchsorted(unique, np.where(present, nums, unique[0]))
    cats = np.where(present, labels[position], None)
    per_value = np.bincount(position[present], minlength=len(unique))
    return cats, {label: int(c) for label, c in zip(labels, per_value, strict=True) if c}


def _numeric_family(info: ColumnInfo, nums: np.ndarray, mode: str, positive: str | None):
    valid = nums[~np.isnan(nums)]
    info.n_missing = info.n - len(valid)
    if not len(valid):
        info.type = "empty"
        return info, None, None
    unique = np.unique(valid)
    info.n_unique = len(unique)
    auto = mode == "n"
    all_integers = bool(np.all(np.mod(valid, 1) == 0))

    if len(unique) <= 1:
        info.type = "constant"
        return info, nums, None
    if auto and len(unique) == 2:
        info.type = "binary"
        labels = [_label(unique[0]), _label(unique[1])]
        info.levels = labels if positive != labels[0] else labels[::-1]
        pos_value = unique[1] if info.levels[1] == labels[1] else unique[0]
        binary = np.where(np.isnan(nums), np.nan, (nums == pos_value).astype(float))
        cats, info.counts = _labels_and_counts(nums, unique)
        return info, binary, cats

    sequential = bool(np.all(np.diff(unique) == 1))
    unique_ids = len(unique) == len(valid) and len(valid) >= MIN_ROWS_FOR_ID and (_ID_NAME.search(info.name) or (sequential and not _TIME_NAME.search(info.name)))
    repeated_key = bool(_KEY_NAME.search(info.name)) and len(unique) > 2
    if auto and all_integers and (unique_ids or repeated_key):
        info.type = "id"
        return info, nums, None

    if mode == "ordinal" or (auto and all_integers and len(unique) <= MAX_ORDINAL_LEVELS and len(valid) >= 15):
        info.type = "ordinal"
        info.levels = [_label(u) for u in unique]
        cats, info.counts = _labels_and_counts(nums, unique)
        return info, nums, cats

    info.type = "numeric"
    return info, nums, None


def _categorical(info: ColumnInfo, texts: np.ndarray, counts: dict[str, int], mode: str, filled: int, positive: str | None):
    info.counts = counts
    keys = sorted(info.counts, key=lambda k: -info.counts[k])
    info.n_unique = len(keys)
    cats = texts
    if len(keys) <= 1:
        info.type = "constant"
        return info, None, cats

    if mode == "c":
        if len(keys) == 2:
            info.type = "binary"
            pos = positive if positive in keys else next((k for k in keys if _YES.match(k)), keys[1])
            info.levels = [next(k for k in keys if k != pos), pos]
            binary = np.where(pd.isna(texts), np.nan, (texts == pos).astype(float))
            return info, binary, cats
        if len(keys) / filled > 0.9 and len(keys) > 12:
            info.type = "id" if _ID_NAME.search(info.name) else "text"
            return info, None, None
        if len(keys) > MAX_CATEGORY_LEVELS:
            info.type = "text"
            return info, None, None

    info.type = "categorical"
    info.levels = keys                       # most frequent first: it becomes the reference level
    return info, None, cats




def _label(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def type_dataset(frame: pd.DataFrame, *, dataset_id: str, version: int, name: str, is_sample: bool, overrides: dict) -> TypedDataset:
    types = overrides.get("types", {})
    positives = overrides.get("positive", {})
    columns, numeric, categories = [], {}, {}
    for column_name in frame.columns:
        info, nums, cats = build_column(column_name, frame[column_name], types.get(column_name, "auto"), positives.get(column_name))
        if info.type == "empty":
            continue
        columns.append(info)
        if nums is not None:
            numeric[column_name] = nums
        if cats is not None:
            categories[column_name] = cats
    return TypedDataset(dataset_id, version, name, is_sample, frame, columns, numeric, categories)
