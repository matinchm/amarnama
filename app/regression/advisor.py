"""Which methods to recommend for this data, and why.

The base recommendation follows the outcome type. For a numeric or count outcome with predictors chosen, three quick
diagnostics run in the background (a few milliseconds each, cached): heteroskedasticity, non-normal residuals with outliers,
and collinearity (for counts: overdispersion and excess zeros instead). Results of tests the user ran on the Tests tab
for the same variables (panel, endogeneity, autocorrelation) are used too, so what the user learns there carries over.
Every recommendation is {"id", "flags", "reason": {"key", "params"}, "source"}; the reason is a dictionary key."""

import logging

import numpy as np

from app.core import cache
from app.datasets.typing import TypedDataset
from app.hypothesis import runner
from app.hypothesis.inputs import Unavailable
from app.regression.methods import default_method
from app.regression.spec import ModelSpec

logger = logging.getLogger(__name__)
MAX_RECOMMENDED = 4
ADVICE_TTL = 3600


def _item(method: str, reason: str, *, source: str, flags: dict | None = None, **params) -> dict:
    return {"id": method, "flags": flags or {}, "reason": {"key": reason, "params": params}, "source": source}


def _quick_checks(ds: TypedDataset, spec: ModelSpec) -> dict:
    """The background diagnostics as plain booleans; anything that cannot run is simply absent."""
    inputs = runner.inputs_from(ds, spec, None)
    out: dict = {}
    try:
        outcome = inputs.numeric_y()
        values = ds.numeric[outcome.name]
        values = values[np.isfinite(values)]
        if np.all(values >= 0) and np.all(np.mod(values, 1) == 0) and len(np.unique(values)) > 2 and np.median(values) <= 20:     # looks like a count
            for key in ("overdispersion", "zeroinfl"):
                result = runner.run_test(runner.BY_ID[key], inputs)
                if result["status"] == "ok":
                    out[key] = bool(result["problem"])
        for key in ("bp", "white", "jb", "vif"):
            result = runner.run_test(runner.BY_ID[key], inputs)
            if result["status"] == "ok":
                out[key] = bool(result["problem"])
        if "cook" not in out:
            result = runner.run_test(runner.BY_ID["cook"], inputs)
            if result["status"] == "ok":
                out["cook"] = bool(result["problem"])
    except Unavailable:
        pass
    except Exception as error:                      # advice must never break the page
        logger.warning("quick checks failed: %s", error)
    return out


def _stored(ds: TypedDataset, spec: ModelSpec, test_id: str) -> bool | None:
    result = runner.stored_result(ds, spec, None, test_id)
    return None if result is None or result.get("status") != "ok" else bool(result["problem"])


def recommend(ds: TypedDataset, outcome, spec: ModelSpec) -> list[dict]:
    key = cache.make_key("advice", ds.dataset_id, ds.version, spec.y, sorted(spec.x), spec.entity, sorted(spec.endog), sorted(spec.inst))
    cached = cache.get_json(key)
    if cached is not None:
        return cached
    advice = _recommend(ds, outcome, spec)
    cache.set_json(key, advice, ttl=ADVICE_TTL)
    return advice


def _recommend(ds: TypedDataset, outcome, spec: ModelSpec) -> list[dict]:
    base = default_method(outcome)
    items: list[dict] = []
    if outcome.type == "binary":
        return [_item("logit", "adv.logit", source="type"), _item("probit", "adv.probit", source="type"), _item("cloglog", "adv.cloglog", source="type")]
    if outcome.type == "ordinal":
        return [_item("ologit", "adv.ologit", source="type"), _item("oprobit", "adv.oprobit", source="type")]
    if outcome.type == "categorical":
        return [_item("mlogit", "adv.mlogit", source="type")]
    if outcome.type != "numeric" and outcome.type != "ordinal":
        return [_item(base, "adv.base", source="type")]

    checks = _quick_checks(ds, spec) if spec.x else {}
    is_count = "overdispersion" in checks
    if is_count:
        if checks.get("overdispersion"):
            items.append(_item("negbin", "adv.negbin", source="check"))
        else:
            items.append(_item("poisson", "adv.poisson", source="check"))
        if checks.get("zeroinfl"):
            items.append(_item("zip", "adv.zip", source="check"))
        if not checks.get("overdispersion"):
            items.append(_item("negbin", "adv.negbinAlt", source="type"))
        return items[:MAX_RECOMMENDED]

    if checks.get("bp") or checks.get("white"):
        items.append(_item("ols", "adv.robust", source="check", flags={"robust": True}))
        items.append(_item("wls", "adv.wls", source="check"))
    else:
        items.append(_item("ols", "adv.ols", source="check" if spec.x else "type"))
    if checks.get("jb") and checks.get("cook"):
        items.append(_item("rlm", "adv.rlm", source="check"))
        items.append(_item("quantile", "adv.quantile", source="check"))
    elif checks.get("cook"):
        items.append(_item("rlm", "adv.rlm", source="check"))
    if checks.get("vif"):
        items.append(_item("ridge", "adv.ridge", source="check"))

    autocorrelation = _stored(ds, spec, "bg") or _stored(ds, spec, "dw")
    if autocorrelation:
        items.append(_item("olshac", "adv.hac", source="test"))
    if spec.entity:
        hausman = _stored(ds, spec, "hausman")
        if hausman is True:
            items.insert(0, _item("fe", "adv.fe", source="test"))
        elif hausman is False:
            items.insert(0, _item("re", "adv.re", source="test"))
    if spec.endog and spec.inst and _stored(ds, spec, "dwh"):
        items.insert(0, _item("iv", "adv.iv", source="test"))

    seen, unique = set(), []
    for item in items:
        marker = (item["id"], tuple(sorted(item["flags"])))
        if marker not in seen:
            seen.add(marker)
            unique.append(item)
    return unique[:MAX_RECOMMENDED]
