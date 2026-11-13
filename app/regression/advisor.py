"""Which methods to recommend for this data, and why.

Behind the scenes the advisor runs **every diagnostic test that applies** to the chosen variables (the same catalogue as the
Tests tab, about a second even on large data) and recommends from all of the results. None of them is shown to the user unless
they open that test on the Tests tab: what the user sees there is only what they ran themselves. The recommendation card says
how many tests were behind the advice and which ones flagged a problem.
Every recommendation is {"id", "flags", "reason": {"key", "params"}, "source"}; the reason is a dictionary key."""

import logging

import numpy as np

from app.core import cache
from app.datasets.typing import TypedDataset
from app.hypothesis import runner
from app.hypothesis.catalog import TESTS
from app.regression.methods import default_method
from app.regression.spec import ModelSpec

logger = logging.getLogger(__name__)
MAX_RECOMMENDED = 5
ADVISOR_VERSION = "2.0"          # changes whenever the decision rules change; stored with every decision log
ADVICE_TTL = 3600
SKIPPED = frozenset({"dagostino"})     # normality of the outcome itself says nothing about the model (the residual tests do)
TIME_TESTS = frozenset({"dw", "bg", "ljung", "adf", "kpss", "coint", "granger"})     # meaningful only when a time variable orders the rows
NOTE_ONLY = ("reset", "chow", "cusum")                                                # flagged problems with no single method that fixes them


def _item(method: str, reason: str, *, source: str, flags: dict | None = None, **params) -> dict:
    return {"id": method, "flags": flags or {}, "reason": {"key": reason, "params": params}, "source": source}


def background_results(ds: TypedDataset, spec: ModelSpec) -> dict[str, bool]:
    """test id -> True when the test flags a problem, for every test that ran. Nothing is stored where the Tests tab would show it."""
    inputs = runner.inputs_from(ds, spec, None)
    out: dict[str, bool] = {}
    for test in TESTS:
        if runner.setup_missing(test, spec, None):
            continue
        if test.id in SKIPPED or (test.id in TIME_TESTS and not spec.time):
            continue
        result = runner.run_test(test, inputs)
        if result["status"] == "ok":
            out[test.id] = bool(result["problem"])
    return out


def analysis(ds: TypedDataset, outcome, spec: ModelSpec) -> dict:
    """{"items": recommendations, "summary": {"count", "flagged"}} cached per (dataset, variables)."""
    key = cache.make_key("advice2", ds.dataset_id, ds.version, spec.y, sorted(spec.x), spec.entity, spec.time, sorted(spec.endog), sorted(spec.inst))
    cached = cache.get_json(key)
    if cached is not None:
        return cached
    flags = _safe_results(ds, spec) if (spec.x and outcome.type in ("numeric", "binary")) else {}
    result = {"items": _decide(ds, outcome, spec, flags), "summary": {"count": len(flags), "flagged": sorted(k for k, v in flags.items() if v)}}
    cache.set_json(key, result, ttl=ADVICE_TTL)
    return result


def _safe_results(ds: TypedDataset, spec: ModelSpec) -> dict[str, bool]:
    try:
        return _results(ds, spec)
    except Exception as error:                      # advice must never break the page
        logger.warning("background tests failed: %s", error)
        return {}


def _results(ds: TypedDataset, spec: ModelSpec) -> dict[str, bool]:
    return background_results(ds, spec)


def recommend(ds: TypedDataset, outcome, spec: ModelSpec) -> list[dict]:
    return analysis(ds, outcome, spec)["items"]


def summary(ds: TypedDataset, outcome, spec: ModelSpec) -> dict:
    return analysis(ds, outcome, spec)["summary"]


def _recommend(ds: TypedDataset, outcome, spec: ModelSpec) -> list[dict]:
    """The decision rules applied to freshly computed test results (used by tests and the Monte Carlo study)."""
    flags = _safe_results(ds, spec) if (spec.x and outcome.type in ("numeric", "binary")) else {}
    return _decide(ds, outcome, spec, flags)


def _is_count_like(ds: TypedDataset, outcome) -> bool:
    values = ds.numeric.get(outcome.name)
    if values is None:
        return False
    values = values[np.isfinite(values)]
    return bool(len(values)) and bool(np.all(values >= 0)) and bool(np.all(np.mod(values, 1) == 0)) and len(np.unique(values)) > 2 and bool(np.median(values) <= 20)


def _decide(ds: TypedDataset, outcome, spec: ModelSpec, f: dict[str, bool]) -> list[dict]:
    base = default_method(outcome)
    if outcome.type == "binary":
        items = [_item("logit", "adv.logit", source="type"), _item("probit", "adv.probit", source="type"), _item("cloglog", "adv.cloglog", source="type")]
        if f.get("hosmer"):                                          # the logit fits poorly: lead with the asymmetric link
            items = [_item("cloglog", "adv.hosmer", source="test"), items[0], items[1]]
        return items
    if outcome.type == "ordinal":
        return [_item("ologit", "adv.ologit", source="type"), _item("oprobit", "adv.oprobit", source="type")]
    if outcome.type == "categorical":
        return [_item("mlogit", "adv.mlogit", source="type")]
    if outcome.type != "numeric":
        return [_item(base, "adv.base", source="type")]

    items: list[dict] = []
    if _is_count_like(ds, outcome) and "overdispersion" in f:
        over = f["overdispersion"]
        zeros = f.get("zeroinfl") or f.get("vuong")
        if over:
            # both zero tests compare with Poisson, so overdispersion alone makes them flag: negative binomial leads, the zero-inflated one is an alternative
            items.append(_item("negbin", "adv.negbin", source="test"))
            if zeros:
                items.append(_item("zinb", "adv.zinb", source="test"))
        else:
            if zeros:
                items.append(_item("zip", "adv.zip", source="test"))
            items.append(_item("poisson", "adv.poisson", source="test"))
            items.append(_item("negbin", "adv.negbinAlt", source="type"))
        return _unique(items)

    # structure of the data comes first: endogeneity, panel, time
    if spec.endog and spec.inst and f.get("dwh"):
        items.append(_item("liml", "adv.liml", source="test") if f.get("weak") else _item("iv", "adv.iv", source="test"))
    if spec.entity:
        if "hausman" in f:
            items.append(_item("fe", "adv.fe", source="test") if f["hausman"] else _item("re", "adv.re", source="test"))
        if f.get("poolability") is False:
            items.append(_item("ols", "adv.poolOls", source="test", flags={"robust": True}))

    heteroskedastic = any(f.get(k) for k in ("bp", "white", "gq", "levene", "bartlett"))
    if heteroskedastic:
        items.append(_item("ols", "adv.robust", source="test", flags={"robust": True}))
        items.append(_item("wls", "adv.wls", source="test"))
    else:
        items.append(_item("ols", "adv.ols", source="test" if f else "type"))
    if spec.time:
        if any(f.get(k) for k in ("dw", "bg", "ljung")):
            items.append(_item("olshac", "adv.hac", source="test"))
            items.append(_item("glsar", "adv.glsar", source="test"))
        if f.get("adf") and f.get("coint") is False:
            items.append(_item("ecm", "adv.ecm", source="test"))
        elif f.get("adf"):
            items.append(_item("ardl", "adv.ardl", source="test"))
    if f.get("jb") or f.get("shapiro"):
        items.append(_item("rlm", "adv.rlm", source="test"))
        if f.get("cook"):
            items.append(_item("quantile", "adv.quantile", source="test"))
    elif f.get("cook"):
        items.append(_item("rlm", "adv.rlm", source="test"))
    if f.get("vif"):
        items.append(_item("ridge", "adv.ridge", source="test"))
    return _unique(items)


def _unique(items: list[dict]) -> list[dict]:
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

## What runs

When variables are chosen, the advisor runs **every test of the Tests tab that applies** to them, in the background, on the same
data (about a second even on very large data, cached for an hour per set of variables). The results are not shown anywhere unless
the user runs the same test on the Tests tab; the recommendation card only says how many tests were behind the advice and which
ones flagged a problem. The D'Agostino test (normality of the outcome itself, not of the residuals) is left out. Tests that need a time order (`dw`, `bg`, `ljung`, `adf`, `kpss`, `coint`, `granger`) are used **only
when a time variable is chosen**: without it the stored row order is not a time order and their results would mean nothing.

## Rules, in order

1. **Binary outcome** → `logit`, `probit`, `cloglog`; when the Hosmer-Lemeshow test (`hosmer`) flags a poor logit fit, `cloglog` leads.
2. **Ordinal outcome** → `ologit`, `oprobit`.
3. **Categorical outcome** → `mlogit`.
4. **Count-like numeric outcome** (every value a non-negative integer, at least three distinct values, median at most 20):
   when `overdispersion` flags: `negbin` first, and `zinb` as an alternative if `zeroinfl` or `vuong` also flag (both compare with
   Poisson, so overdispersion alone can make them flag; the procedure cannot tell the two apart); otherwise: `zip` when `zeroinfl` or
   `vuong` flags excess zeros, then `poisson`, and `negbin` last as the alternative.
5. **Other numeric outcomes**, in this order, then de-duplicated, at most 5 kept:
   1. endogenous variables and instruments chosen and `dwh` flags endogeneity → `iv`, or `liml` when `weak` flags weak instruments;
   2. an entity is chosen: `fe` when `hausman` flags, `re` when it does not; and `ols` with robust errors when `poolability`
      finds no unit effects;
   3. any of `bp`, `white`, `gq`, `levene`, `bartlett` flags → `ols` with robust errors, then `wls`; otherwise `ols`;
   4. a time variable is chosen: any of `dw`, `bg`, `ljung` flags → `olshac`, then `glsar`; `adf` flags a unit root and `coint`
      finds no cointegration → `ecm`; `adf` flags a unit root otherwise → `ardl`;
   5. `jb` or `shapiro` flags → `rlm`, and also `quantile` when `cook` flags influential rows; `cook` alone → `rlm`;
   6. `vif` flags collinearity → `ridge`.
6. **Flagged problems that have no single method** (`reset`, `chow`, `cusum`) are counted in the summary shown to the user
   but do not change the list.

A test "flags" when its `problem` field is true (the decision rule written on each test card). Raw (unadjusted) p-values are used.

## What the procedure does not do

It is a **pretest procedure**: the method is chosen with tests computed on the same data, so the reported standard errors
of the chosen method do not account for the selection step (Judge and Bock 1978; Leeb and Potscher 2005). Every
recommendation is shown with that disclosure, and the report lists the tests behind the choice. Running more tests makes the
selection step larger, not smaller. For intervals that include the selection step, bootstrap the whole workflow
(`workflow_boot.py`).

OLS uses robust (HC1) standard errors by default from 50 observations, because that choice does not depend on a pretest.
"""


def render_procedure() -> str:
    return PROCEDURE_TITLE.format(version=ADVISOR_VERSION) + "\n" + PROCEDURE_BODY
