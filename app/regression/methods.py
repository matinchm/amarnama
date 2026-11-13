"""Registry of regression methods: which outcomes each fits naturally, how it is reported and how it is grouped.

family: linear | binary | count | ordinal | multinomial | penalized  (decides the report layout)
group:  where the method appears in the list (linear, robust, glm, limited, panel, iv, count, binary, ordinal, categorical, penalized, timeseries)
Display names are in the dictionaries as `method.<id>`. The list covers the estimation commands of Stata; methods in
the registry are all runnable; nothing is listed as "coming soon".
"""

from dataclasses import dataclass
from collections.abc import Callable

import numpy as np

from app.datasets.typing import ColumnInfo, TypedDataset


def _values(ds: TypedDataset, col: ColumnInfo) -> np.ndarray:
    values = ds.numeric[col.name]
    return values[~np.isnan(values)]


def is_count_like(ds: TypedDataset, col: ColumnInfo) -> bool:
    if not col.is_numeric:
        return False
    values = _values(ds, col)
    return bool(len(values)) and bool(np.all(values >= 0)) and bool(np.all(np.mod(values, 1) == 0))


def is_positive(ds: TypedDataset, col: ColumnInfo) -> bool:
    if col.type != "numeric":
        return False
    values = _values(ds, col)
    return bool(len(values)) and bool(np.all(values > 0))


def is_proportion(ds: TypedDataset, col: ColumnInfo, *, strict: bool = False) -> bool:
    if col.type != "numeric":
        return False
    values = _values(ds, col)
    if not len(values):
        return False
    return bool(np.all((values > 0) & (values < 1))) if strict else bool(np.all((values >= 0) & (values <= 1)))


@dataclass(frozen=True)
class Method:
    id: str
    family: str
    applies: Callable[[TypedDataset, ColumnInfo], bool]
    group: str
    needs: str = ""                 # "", "entity" or "instruments": what the model form must ask for


def _numeric(ds: TypedDataset, col: ColumnInfo) -> bool:
    return col.is_numeric


def _binary(ds: TypedDataset, col: ColumnInfo) -> bool:
    return col.type == "binary"


METHODS: dict[str, Method] = {m.id: m for m in [
    # linear
    Method("ols", "linear", lambda ds, y: y.is_numeric or y.type == "binary", "linear"),   # binary Y = linear probability model
    Method("wls", "linear", _numeric, "linear"),
    Method("olshac", "linear", _numeric, "linear"),
    Method("glsar", "linear", _numeric, "linear"),
    Method("quantile", "linear", _numeric, "robust"),
    Method("rlm", "linear", _numeric, "robust"),
    # generalized linear models and limited outcomes
    Method("gausslog", "linear", is_positive, "glm"),
    Method("gamma", "linear", is_positive, "glm"),
    Method("invgauss", "linear", is_positive, "glm"),
    Method("fraclogit", "linear", lambda ds, y: is_proportion(ds, y), "limited"),
    Method("beta", "linear", lambda ds, y: is_proportion(ds, y, strict=True), "limited"),
    Method("tobit", "linear", _numeric, "limited"),
    # panel and instrumental variables
    Method("fe", "linear", _numeric, "panel", "entity"),
    Method("re", "linear", _numeric, "panel", "entity"),
    Method("be", "linear", _numeric, "panel", "entity"),
    Method("fd", "linear", _numeric, "panel", "entity"),
    Method("iv", "linear", _numeric, "iv", "instruments"),
    Method("liml", "linear", _numeric, "iv", "instruments"),
    Method("gmm", "linear", _numeric, "iv", "instruments"),
    # time series
    Method("arima", "linear", _numeric, "timeseries"),
    Method("var", "linear", _numeric, "timeseries"),
    Method("ardl", "linear", _numeric, "timeseries"),
    Method("ecm", "linear", _numeric, "timeseries"),
    # penalized
    Method("lasso", "penalized", _numeric, "penalized"),
    Method("ridge", "penalized", _numeric, "penalized"),
    Method("enet", "penalized", _numeric, "penalized"),
    # counts
    Method("poisson", "count", is_count_like, "count"),
    Method("negbin", "count", is_count_like, "count"),
    Method("genpoisson", "count", is_count_like, "count"),
    Method("zip", "count", is_count_like, "count"),
    Method("zinb", "count", is_count_like, "count"),
    # binary, ordinal, categorical
    Method("logit", "binary", _binary, "binary"),
    Method("probit", "binary", _binary, "binary"),
    Method("cloglog", "binary", _binary, "binary"),
    Method("ologit", "ordinal", lambda ds, y: y.type == "ordinal", "ordinal"),
    Method("oprobit", "ordinal", lambda ds, y: y.type == "ordinal", "ordinal"),
    Method("mlogit", "multinomial", lambda ds, y: y.type == "categorical", "categorical"),
]}

GROUP_ORDER = ("linear", "robust", "glm", "limited", "panel", "iv", "penalized", "count", "binary", "ordinal", "categorical", "timeseries")

# Everyday methods estimate as soon as the selection changes; the rest wait for "Estimate model".
AUTO_RUN_METHODS = frozenset({"ols", "logit", "probit"})
ROBUST_METHODS = frozenset({"ols", "iv", "liml", "gmm", "logit", "probit", "cloglog", "poisson", "negbin", "gausslog", "gamma", "invgauss", "fraclogit"})
CLUSTER_METHODS = frozenset({"ols"})
ENTITY_METHODS = frozenset({"fe", "re", "be", "fd"})
# methods whose result depends on the order of the rows: without a time variable the stored order is assumed to be time order
ORDER_METHODS = frozenset({"olshac", "glsar", "fd", "arima", "var", "ardl", "ecm"})
TIME_SERIES_METHODS = frozenset({"arima", "var", "ardl", "ecm"})
WEIGHT_METHODS = frozenset({"ols", "logit", "probit", "poisson"})      # methods that accept a sampling-weight column
IV_METHODS = frozenset({"iv", "liml", "gmm"})
# the outcome can be log-transformed for these (a log link or a bounded outcome already handles scale)
LOG_METHODS = frozenset({"ols", "wls", "olshac", "glsar", "quantile", "rlm", "fe", "re", "be", "fd", "iv", "liml", "gmm", "lasso", "ridge", "enet", "arima", "ardl", "ecm"})
T_METHODS = frozenset({"ols", "fe", "iv", "wls", "olshac", "glsar", "re", "be", "fd", "liml"})


def uses_t_statistic(method: str) -> bool:
    return method in T_METHODS


def methods_for(ds: TypedDataset, outcome: ColumnInfo) -> list[Method]:
    """Methods that fit this outcome naturally."""
    return [m for m in METHODS.values() if m.applies(ds, outcome)]


def default_method(outcome: ColumnInfo) -> str:
    return {"binary": "logit", "categorical": "mlogit", "ordinal": "ologit"}.get(outcome.type, "ols")
