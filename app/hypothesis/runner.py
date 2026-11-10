"""Running tests, and remembering results so the method advisor can use what the user already ran."""

import logging
import time

from app.core import cache
from app.datasets.typing import TypedDataset
from app.hypothesis.catalog import BY_ID, TESTS, TestDef
from app.hypothesis.inputs import TestInputs, Unavailable
from app.regression.spec import ModelSpec

logger = logging.getLogger(__name__)
RESULT_TTL = 24 * 3600


def inputs_from(ds: TypedDataset, spec: ModelSpec, var: str | None) -> TestInputs:
    return TestInputs(ds=ds, y=ds.column(spec.y), xs=list(spec.x), entity=spec.entity, endog=list(spec.endog), inst=list(spec.inst), var=var or None)


def setup_missing(test: TestDef, spec: ModelSpec, var: str | None) -> str | None:
    """Dictionary key explaining what is still missing, or None when the test can run."""
    if test.setup == "series":
        return None if (var or spec.y) else "tst.needY"
    if not spec.y:
        return "tst.needY"
    if not spec.x:
        return "tst.needX"
    if test.setup == "panel" and not spec.entity:
        return "tst.needEntity"
    if test.setup == "iv" and not (spec.endog and spec.inst):
        return "tst.needEndog"
    return None


def result_key(dataset_id: str, version: int, test_id: str, spec: ModelSpec, var: str | None) -> str:
    return cache.make_key("testresult", dataset_id, version, test_id, spec.y, sorted(spec.x), spec.entity, sorted(spec.endog), sorted(spec.inst), var)


def run_test(test: TestDef, inputs: TestInputs) -> dict:
    started = time.perf_counter()
    try:
        result = test.run(inputs)
        result["status"] = "ok"
        result["n"] = inputs.n_used()
    except Unavailable as error:
        result = {"status": "unavailable", "reason": {"key": error.key, "params": error.params}}
    except Exception as error:                        # statsmodels raises many kinds of errors; the page shows a message
        logger.warning("test %s failed: %s", test.id, error)
        result = {"status": "failed"}
    result["seconds"] = round(time.perf_counter() - started, 3)
    return result


def run_and_store(ds: TypedDataset, spec: ModelSpec, var: str | None, test_id: str) -> dict:
    test = BY_ID[test_id]
    result = run_test(test, inputs_from(ds, spec, var))
    if result["status"] == "ok":
        cache.set_json(result_key(ds.dataset_id, ds.version, test_id, spec, var), result, ttl=RESULT_TTL)
    return result


def stored_result(ds: TypedDataset, spec: ModelSpec, var: str | None, test_id: str) -> dict | None:
    return cache.get_json(result_key(ds.dataset_id, ds.version, test_id, spec, var))


def run_all(ds: TypedDataset, spec: ModelSpec, var: str | None) -> dict[str, dict]:
    """Every test that has what it needs, sharing one set of inputs (the OLS fit is computed once)."""
    inputs = inputs_from(ds, spec, var)
    results: dict[str, dict] = {}
    for test in TESTS:
        if setup_missing(test, spec, var):
            continue
        result = run_test(test, inputs)
        if result["status"] == "ok":
            cache.set_json(result_key(ds.dataset_id, ds.version, test.id, spec, var), result, ttl=RESULT_TTL)
        results[test.id] = result
    return results
