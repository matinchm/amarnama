"""Registry of regression methods: which outcomes each fits and how it is reported.

family: linear | binary | count | ordinal | multinomial | penalized  (decides the report layout)
Display names are in the dictionaries as `method.<id>`.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from app.datasets.typing import ColumnInfo, TypedDataset


def is_count_like(ds: TypedDataset, col: ColumnInfo) -> bool:
    if not col.is_numeric:
        return False
    values = ds.numeric[col.name]
    values = values[~np.isnan(values)]
    return bool(len(values)) and bool(np.all(values >= 0)) and bool(np.all(np.mod(values, 1) == 0))


@dataclass(frozen=True)
class Method:
    id: str
    family: str
    applies: Callable[[TypedDataset, ColumnInfo], bool]


def _numeric(ds: TypedDataset, col: ColumnInfo) -> bool:
    return col.is_numeric


METHODS: dict[str, Method] = {m.id: m for m in [
    Method("ols", "linear", lambda ds, y: y.is_numeric or y.type == "binary"),   # binary Y = linear probability model
    Method("quantile", "linear", _numeric),
    Method("fe", "linear", _numeric),
    Method("iv", "linear", _numeric),
    Method("lasso", "penalized", _numeric),
    Method("ridge", "penalized", _numeric),
    Method("poisson", "count", is_count_like),
    Method("negbin", "count", is_count_like),
    Method("logit", "binary", lambda ds, y: y.type == "binary"),
    Method("probit", "binary", lambda ds, y: y.type == "binary"),
    Method("ologit", "ordinal", lambda ds, y: y.type == "ordinal"),
    Method("mlogit", "multinomial", lambda ds, y: y.type == "categorical"),
]}

# Everyday methods estimate as soon as the selection changes; the rest wait for "Estimate model".
AUTO_RUN_METHODS = frozenset({"ols", "logit", "probit"})
ROBUST_METHODS = frozenset({"ols", "iv", "logit", "probit", "poisson", "negbin"})
CLUSTER_METHODS = frozenset({"ols"})


def uses_t_statistic(method: str) -> bool:
    return method in ("ols", "fe", "iv")


def methods_for(ds: TypedDataset, outcome: ColumnInfo) -> list[Method]:
    return [m for m in METHODS.values() if m.applies(ds, outcome)]


def default_method(outcome: ColumnInfo) -> str:
    return {"binary": "logit", "categorical": "mlogit", "ordinal": "ologit"}.get(outcome.type, "ols")
