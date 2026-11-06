"""Loading a dataset for analysis: Parquet file → typed dataset, kept in a small per-process cache."""

from collections import OrderedDict
from threading import Lock

import pandas as pd

from app.core.storage import dataset_path
from app.datasets.typing import TypedDataset, type_dataset

_CACHE_SIZE = 8
_cache: OrderedDict[tuple[str, int], TypedDataset] = OrderedDict()
_lock = Lock()


def load_typed(*, dataset_id: str, version: int, storage_key: str, name: str, is_sample: bool, overrides: dict) -> TypedDataset:
    """Typed view of a stored dataset. Cached per (dataset, version), so type corrections invalidate it."""
    key = (dataset_id, version)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    frame = pd.read_parquet(dataset_path(storage_key))
    typed = type_dataset(frame, dataset_id=dataset_id, version=version, name=name, is_sample=is_sample, overrides=overrides)
    with _lock:
        _cache[key] = typed
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return typed


def load_for(dataset) -> TypedDataset:
    """Convenience wrapper taking a Dataset row (or anything with the same attributes)."""
    return load_typed(
        dataset_id=str(dataset.id), version=dataset.version, storage_key=dataset.storage_key,
        name=dataset.name, is_sample=dataset.is_sample, overrides=dataset.overrides or {},
    )


def dataset_ref(dataset) -> dict:
    """Plain description of a dataset that can be sent to a Celery task."""
    return {
        "dataset_id": str(dataset.id), "version": dataset.version, "storage_key": dataset.storage_key,
        "name": dataset.name, "is_sample": dataset.is_sample, "overrides": dataset.overrides or {},
    }
