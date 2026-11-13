"""Background model fitting for large datasets (results go to the Redis cache)."""

import logging

from app.core import cache
from app.core.celery_app import celery
from app.datasets.loader import load_typed
from app.datasets.typing import TypedDataset
from app.regression.diagnostics import message
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec
from app.regression.workflow_boot import bootstrap_workflow

logger = logging.getLogger(__name__)
ERROR_TTL = 600            # an unexpected failure is retried after this, not cached for a day


def model_cache_key(dataset_id: str, version: int, spec: ModelSpec) -> str:
    return cache.make_key("model", dataset_id, version, spec.key())


def fit_and_cache(typed: TypedDataset, spec: ModelSpec) -> dict:
    """Fit and store the result. An unexpected failure is stored as an error too, so a polling page stops waiting."""
    key = model_cache_key(typed.dataset_id, typed.version, spec)
    try:
        result = fit_model(typed, spec)
    except Exception:
        logger.exception("model fit failed")
        result = {"error": message("err.generic")}
        cache.set_json(key, result, ttl=ERROR_TTL)
        return result
    cache.set_json(key, result)
    return result


@celery.task(name="regression.fit_model")
def fit_model_task(ref: dict, spec: dict) -> bool:
    fit_and_cache(load_typed(**ref), ModelSpec(**spec))
    return True


def boot_cache_key(dataset_id: str, version: int, spec: ModelSpec, B: int) -> str:
    return cache.make_key("honest", dataset_id, version, spec.key(), B)


@celery.task(name="regression.bootstrap_workflow")
def bootstrap_workflow_task(ref: dict, spec: dict, B: int) -> bool:
    """Honest intervals: bootstrap the whole advisor workflow in the worker and cache the result."""
    from app.regression import decisions

    typed = load_typed(**ref)
    model_spec = ModelSpec(**spec)
    key = boot_cache_key(typed.dataset_id, typed.version, model_spec, B)
    try:
        log = decisions.collect(typed, model_spec)
        result = bootstrap_workflow(typed, model_spec, B=B, seed=0, test_ids=[t["id"] for t in log["tests"]])
    except Exception:
        logger.exception("workflow bootstrap failed")
        result = {"error": message("err.generic")}
    cache.set_json(key, result)
    return True
