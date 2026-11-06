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
_KEY_NAME = re.compile(r"(^|[_\-.\s])(id|key|pkey|uid|code|کد|شناسه)$|^(id|key|pkey)[_\-.\s\d]", re.I)
_DATE_TEXT = re.compile(r"^\d{2,4}[-/.]\d{1,2}[-/.]\d{1,4}$")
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

def _count(values: list[str | None]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for v in values:
        if v is not None:
            counts[v] = counts.get(v, 0) + 1
    return counts


def build_column(name: str, series: pd.Series, forced: str = "auto", positive: str | None = None):
    """Type one column. Returns (ColumnInfo, numeric array or None, category array or None)."""
    raw = series.tolist()
    n = len(raw)
    info = ColumnInfo(name=name, type="empty", forced=forced, n=n)
    nums = np.full(n, np.nan)
    texts: list[str | None] = [None] * n
    filled = numeric_count = date_count = 0
    is_datetime = pd.api.types.is_datetime64_any_dtype(series)

    for i, value in enumerate(raw):
        if _is_missing(value):
            continue
        filled += 1
        if is_datetime or isinstance(value, pd.Timestamp):
            date_count += 1
            nums[i] = pd.Timestamp(value).value / 1e6
            texts[i] = pd.Timestamp(value).strftime("%Y-%m-%d")
            continue
        text = str(value).strip()
        texts[i] = text
        number = _parse_number(value)
        if not np.isnan(number):
            nums[i] = number
            numeric_count += 1
        elif _DATE_TEXT.match(text.translate(_DIGITS)):
            date_count += 1

    info.n_missing = n - filled
    if not filled:
        return info, None, None

    mode = forced if forced != "auto" else ("date" if date_count / filled > 0.9 else "n" if numeric_count / filled >= 0.95 else "c")
    if mode == "ignore":
        info.type = "id"
        return info, nums, None
    if mode == "date":
        info.type = "date"
        info.n_unique = len({t for t in texts if t})
        return info, nums, None
    if mode in ("n", "numeric", "ordinal"):
        return _numeric_family(info, nums, mode, positive)
    return _categorical(info, texts, mode, filled, positive)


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
        cats = np.array([None if np.isnan(v) else _label(v) for v in nums], dtype=object)
        info.counts = _count(list(cats))
        return info, binary, cats

    sequential = bool(np.all(np.diff(unique) == 1))
    unique_ids = len(unique) == len(valid) and len(valid) >= MIN_ROWS_FOR_ID and (_ID_NAME.search(info.name) or sequential)
    repeated_key = bool(_KEY_NAME.search(info.name)) and len(unique) > 2
    if auto and all_integers and (unique_ids or repeated_key):
        info.type = "id"
        return info, nums, None

    if mode == "ordinal" or (auto and all_integers and len(unique) <= MAX_ORDINAL_LEVELS and len(valid) >= 15):
        info.type = "ordinal"
        info.levels = [_label(u) for u in unique]
        cats = np.array([None if np.isnan(v) else _label(v) for v in nums], dtype=object)
        info.counts = _count(list(cats))
        return info, nums, cats

    info.type = "numeric"
    return info, nums, None


def _categorical(info: ColumnInfo, texts: list[str | None], mode: str, filled: int, positive: str | None):
    info.counts = _count(texts)
    keys = sorted(info.counts, key=lambda k: -info.counts[k])
    info.n_unique = len(keys)
    cats = np.array(texts, dtype=object)
    if len(keys) <= 1:
        info.type = "constant"
        return info, None, cats

    if mode == "c":
        if len(keys) == 2:
            info.type = "binary"
            pos = positive if positive in keys else next((k for k in keys if _YES.match(k)), keys[1])
            info.levels = [next(k for k in keys if k != pos), pos]
            binary = np.array([np.nan if v is None else float(v == pos) for v in texts])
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
