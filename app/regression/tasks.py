"""Background model fitting for large datasets (results go to the Redis cache)."""

from app.core import cache
from app.core.celery_app import celery
from app.datasets.loader import load_typed
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


def model_cache_key(dataset_id: str, version: int, spec: ModelSpec) -> str:
    return cache.make_key("model", dataset_id, version, spec.key())


@celery.task(name="regression.fit_model")
def fit_model_task(ref: dict, spec: dict) -> bool:
    model_spec = ModelSpec(**spec)
    result = fit_model(load_typed(**ref), model_spec)
    cache.set_json(model_cache_key(ref["dataset_id"], ref["version"], model_spec), result)
    return True
