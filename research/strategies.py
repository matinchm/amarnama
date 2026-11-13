"""Estimation strategies compared in the study. All of them go through the real `fit_model`, advisor and tests.

S1 baseline, classical standard errors        S2 baseline, robust standard errors
S3 advisor, first inferential recommendation  S4 advisor after the user ran every test on the Tests tab
S5 oracle: the estimator that is correct for the DGP        S6 advisor + bootstrap of the whole workflow (optional, --b6)

A strategy returns a dict: beta, se, lo, hi (95 % interval), method, ok. Methods without standard errors (penalized) are skipped
by the advisor strategies: the first recommendation that can produce an interval is used."""

import numpy as np

from app.core import cache
from app.datasets.typing import type_dataset
from app.hypothesis import runner
from app.regression import advisor
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec

NO_INFERENCE = frozenset({"lasso", "ridge", "enet"})
STRATEGIES = ("S1", "S2", "S3", "S4", "S5")


memory_cache = cache.in_memory


def typed(frame, name: str = "mc"):
    return type_dataset(frame, dataset_id=name, version=1, name=name, is_sample=False, overrides={})


def _spec(truth: dict, **kw) -> ModelSpec:
    base = {"y": truth["y"], "x": truth["x"], "entity": truth["entity"], "time": truth["time"], "endog": truth["endog"], "inst": truth["inst"]}
    return ModelSpec(**(base | kw))


def _estimate(ds, truth: dict, method: str, robust: bool | None) -> dict:
    spec = _spec(truth, method=method, robust=robust)
    # pooled estimators ignore the panel structure, as a user without diagnostics would (no entity, no time sorting)
    if truth["entity"] and method in ("ols", "poisson", "logit", "wls", "rlm"):
        spec = spec.model_copy(update={"entity": None, "time": None})
    model = fit_model(ds, spec)
    if "error" in model:
        return {"beta": np.nan, "se": np.nan, "lo": np.nan, "hi": np.nan, "method": method, "ok": False}
    row = next((r for r in model["rows"] if r["name"] == truth["target"]), None)
    if row is None or not np.isfinite(row["se"]):
        return {"beta": np.nan if row is None else row["b"], "se": np.nan, "lo": np.nan, "hi": np.nan, "method": method, "ok": False}
    return {"beta": row["b"], "se": row["se"], "lo": row["lo"], "hi": row["hi"], "method": method, "ok": True}


def baseline(ds, truth: dict, robust: bool) -> dict:
    return _estimate(ds, truth, truth["baseline"], robust)


def oracle(ds, truth: dict) -> dict:
    method, robust = truth["oracle"]
    return _estimate(ds, truth, method, robust)


def advised(ds, truth: dict, *, after_all_tests: bool) -> dict:
    """What the advisor recommends (S3) or recommends once every test has been run and stored (S4), fitted as recommended."""
    spec = _spec(truth)
    with memory_cache():
        if after_all_tests:
            # "the user ran every test": the advisor only reads bg, dw, hausman and dwh from the stored results, so those are the ones
            # computed here (identical decisions, without the minutes the other tests would cost over thousands of replications)
            for test_id in ("bg", "dw", "hausman", "dwh"):
                if not runner.setup_missing(runner.BY_ID[test_id], spec, None):
                    runner.run_and_store(ds, spec, None, test_id)
        items = advisor._recommend(ds, ds.column(truth["y"]), spec)
    chosen = next((i for i in items if i["id"] not in NO_INFERENCE), None)
    if chosen is None:
        return {"beta": np.nan, "se": np.nan, "lo": np.nan, "hi": np.nan, "method": "none", "ok": False}
    out = _estimate(ds, truth, chosen["id"], True if chosen["flags"].get("robust") else None)
    out["method"] = chosen["id"] + ("+robust" if chosen["flags"].get("robust") else "")
    return out


def bootstrapped(ds, truth: dict, B: int) -> dict:
    """S6: the advisor workflow with a percentile interval from bootstrapping the whole workflow (point estimate = the workflow's)."""
    from app.hypothesis.catalog import TESTS
    from app.regression.workflow_boot import bootstrap_workflow

    spec = _spec(truth)
    test_ids = [t.id for t in TESTS if t.id in ("bg", "dw", "hausman", "dwh") and not runner.setup_missing(t, spec, None)]
    out = bootstrap_workflow(ds, spec, B=B, seed=0, test_ids=test_ids)
    c = out.get("coefficients", {}).get(truth["target"]) if "error" not in out else None
    if c is None:
        return {"beta": np.nan, "se": np.nan, "lo": np.nan, "hi": np.nan, "method": "none", "ok": False}
    return {"beta": c["estimate"], "se": c["boot_se"], "lo": c["percentile"][0], "hi": c["percentile"][1], "method": out["original_method"], "ok": True}


def run_all_strategies(frame, truth: dict, b6: int = 0) -> dict[str, dict]:
    ds = typed(frame)
    results = {
        "S1": baseline(ds, truth, robust=False), "S2": baseline(ds, truth, robust=True),
        "S3": advised(ds, truth, after_all_tests=False), "S4": advised(ds, truth, after_all_tests=True), "S5": oracle(ds, truth),
    }
    if b6:
        results["S6"] = bootstrapped(ds, truth, b6)
    return results
