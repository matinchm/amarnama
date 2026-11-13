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
ADVISOR_VERSION = "1.1"          # changes whenever the decision rules change; stored with every decision log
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
    if checks.get("jb"):
        items.append(_item("rlm", "adv.rlm", source="check"))
        if checks.get("cook"):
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


PROCEDURE_TITLE = "# The advisor's decision procedure (version {version})"
PROCEDURE_BODY = """
This document is the specification of `app/regression/advisor.py`. A test (`tests/test_advisor_procedure.py`) fails if the
text below and the code disagree, and the advisor version changes whenever a rule changes.

## Inputs

* the type of the outcome (binary, ordinal, categorical, numeric);
* the selected predictors (the checks below run only when there is at least one);
* results the user already produced on the Tests tab for the **same** outcome, predictors, entity and time variable
  (`bg`, `dw`, `hausman`, `dwh`); they are never recomputed here.

## Quick checks (numeric outcomes, computed on the selected variables)

| Check | Test | Flag when |
|---|---|---|
| heteroskedasticity | Breusch-Pagan (`bp`) **or** White (`white`) | p < 0.05 |
| non-normal residuals | Jarque-Bera (`jb`) | p < 0.05 |
| influential rows | Cook's distance (`cook`) | max D > 0.5, or more than 10 % of rows with D > 4/n |
| collinearity | VIF (`vif`) | max VIF > 10 |
| overdispersion (count-like outcome) | Cameron-Trivedi (`overdispersion`) | one-sided p < 0.05 |
| excess zeros (count-like outcome) | `zeroinfl` | one-sided p < 0.05 |

An outcome is **count-like** when every value is a non-negative integer, it takes at least three distinct values and its
median is at most 20.

## Rules, in order

1. **Binary outcome** → `logit`, `probit`, `cloglog`.
2. **Ordinal outcome** → `ologit`, `oprobit`.
3. **Categorical outcome** → `mlogit`.
4. **Count-like numeric outcome** → `negbin` if overdispersed, otherwise `poisson`; add `zip` if there are excess zeros;
   if not overdispersed, list `negbin` last as the alternative.
5. **Other numeric outcomes** (in this order, then de-duplicated, at most 4 kept):
   1. heteroskedasticity flagged → `ols` with robust standard errors, then `wls`; otherwise `ols`;
   2. non-normal residuals → `rlm`, and also `quantile` when there are influential rows too; influential rows alone → `rlm`;
   3. collinearity flagged → `ridge`;
   4. a stored Tests-tab result shows autocorrelation (`bg` or `dw` flagged) → `olshac`;
   5. an entity is chosen and a stored Hausman test exists → `fe` first when it rejects, `re` first when it does not;
   6. endogenous variables and instruments are chosen and a stored Durbin-Wu-Hausman test rejects → `iv` first.

## What the procedure does not do

It is a **pretest procedure**: the method is chosen with tests computed on the same data, so the reported standard errors
of the chosen method do not account for the selection step (Judge and Bock 1978; Leeb and Potscher 2005). Every
recommendation is shown with that disclosure, and the report lists the tests behind the choice. The raw (unadjusted)
p-values are used for decisions; the Tests tab also shows Holm-adjusted p-values for a run of many tests.
For intervals that include the selection step, bootstrap the whole workflow (`workflow_boot.py`).

OLS uses robust (HC1) standard errors by default from 50 observations, because that choice does not depend on a pretest.
"""


def render_procedure() -> str:
    return PROCEDURE_TITLE.format(version=ADVISOR_VERSION) + "\n" + PROCEDURE_BODY
