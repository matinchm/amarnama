"""`fit_model(dataset, spec)` — the single entry point for every regression.

It prepares the data (predictors, dummies, terms, complete rows, collinearity), runs the chosen estimator
and returns one JSON-safe result shape for the pages, exports and cache:
  {method, family, y, n, k, total_rows, rows, fit, se_type, cluster, warnings, dropped, checks, joint_tests, plot, ...}
or {"error": message}. Messages are {"key", "params"} and are translated when rendered.
"""

import logging

import numpy as np
import pandas as pd

from app.datasets.typing import TypedDataset
from app.regression.design import build_predictors, build_terms, complete_rows, dependent_columns
from app.regression.diagnostics import MIN_CLUSTERS, MIN_ROWS_PER_PREDICTOR, message
from app.regression.estimators.common import Context
from app.regression.estimators.likelihood import fit_glm, fit_multinomial, fit_ordered
from app.regression.estimators.linear import fit_fixed_effects, fit_iv, fit_ols, fit_quantile
from app.regression.estimators.penalized import fit_penalized
from app.regression.methods import CLUSTER_METHODS, METHODS, default_method, is_count_like
from app.regression.spec import ModelSpec

logger = logging.getLogger(__name__)

RUNNERS = {
    "ols": fit_ols, "quantile": fit_quantile, "fe": fit_fixed_effects, "iv": fit_iv,
    "lasso": lambda c: fit_penalized(c, "lasso"), "ridge": lambda c: fit_penalized(c, "ridge"),
    "logit": lambda c: fit_glm(c, "logit"), "probit": lambda c: fit_glm(c, "probit"),
    "poisson": lambda c: fit_glm(c, "poisson"), "negbin": lambda c: fit_glm(c, "negbin"),
}


def resolve_method(ds: TypedDataset, spec: ModelSpec) -> str | None:
    outcome = ds.column(spec.y)
    if outcome is None or not outcome.usable:
        return None
    if spec.method in METHODS and METHODS[spec.method].applies(ds, outcome):
        return spec.method
    return default_method(outcome)


def _group_keys(ds: TypedDataset, name: str | None) -> np.ndarray | None:
    """String key per row for an entity/cluster column (None where missing)."""
    if not name or name not in ds.frame.columns:
        return None
    return np.array([None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in ds.frame[name].tolist()], dtype=object)


def _error(key: str, **params) -> dict:
    return {"error": message(key, **params)}


def fit_model(ds: TypedDataset, spec: ModelSpec) -> dict:
    outcome = ds.column(spec.y)
    method = resolve_method(ds, spec)
    if outcome is None or method is None:
        return _error("err.notUsable")
    if method == "fe" and not spec.entity:
        return _error("err.needEntity")
    if method == "iv" and not spec.inst:
        return _error("err.needInstruments")

    columns = [c for c in (ds.column(n) for n in spec.x) if c and c.usable and c.name != outcome.name]
    instrument_columns = [c for c in (ds.column(n) for n in spec.inst) if c and c.usable] if method == "iv" else []
    if method == "iv":
        columns = [c for c in columns if c.name not in spec.inst]
    numeric_like = {c.name: c for c in columns if c.type in ("numeric", "ordinal", "binary")}
    squares = [numeric_like[n] for n in spec.sq if n in numeric_like and numeric_like[n].type != "binary"]
    interaction = (numeric_like[spec.ia], numeric_like[spec.ib]) if spec.ia in numeric_like and spec.ib in numeric_like and spec.ia != spec.ib else None
    predictors = build_predictors(ds, columns, outcome) + build_terms(ds, squares, interaction)
    if not predictors:
        return _error("err.noPredictors")

    # outcome as numbers: category index for ordered/multinomial models
    if method in ("ologit", "mlogit"):
        codes = pd.Categorical(ds.categories[outcome.name], categories=outcome.levels).codes
        y_all = np.where(codes < 0, np.nan, codes.astype(float))
    else:
        y_all = ds.numeric[outcome.name]
    instruments = build_predictors(ds, instrument_columns, outcome)
    group_name = spec.entity if method == "fe" else spec.cluster if method in CLUSTER_METHODS else None
    keys = _group_keys(ds, group_name)
    group_flag = None if keys is None else np.array([np.nan if k is None else 1.0 for k in keys])

    mask = complete_rows([y_all, *(p["values"] for p in predictors), *(p["values"] for p in instruments), *([group_flag] if group_flag is not None else [])])
    y = y_all[mask]
    warnings: list[dict] = []
    family = METHODS[method].family

    use_log = spec.log and family in ("linear", "penalized") and outcome.type != "binary"
    if use_log:
        if np.any(y <= 0):
            return _error("err.logPositive")
        y = np.log(y)
    if method in ("poisson", "negbin") and not is_count_like(ds, outcome):
        return _error("err.countOnly")

    X = np.column_stack([p["values"][mask] for p in predictors])
    dropped: list[str] = []
    if method != "fe":
        dependent = set(dependent_columns(X))
        if dependent:
            dropped = [predictors[j]["name"] for j in sorted(dependent)]
            keep = [j for j in range(len(predictors)) if j not in dependent]
            predictors, X = [predictors[j] for j in keep], X[:, keep]
            warnings.append(message("warn.collinearDropped", names=", ".join(dropped)))
    if not predictors:
        return _error("err.allCollinear")

    n, k = len(y), len(predictors) + 1
    if n < k + 3:
        return _error("err.fewRows", n=n, k=k)
    if n < MIN_ROWS_PER_PREDICTOR * (k - 1) and family != "penalized":
        warnings.append(message("warn.fewRowsPerVar", n=n))
    if ds.row_count > n:
        warnings.append(message("warn.droppedRows", count=ds.row_count - n))
    if use_log:
        warnings.append(message("warn.logY"))

    ctx = Context(spec=spec, outcome=outcome, y=y, X=X, predictors=predictors,
                  column_types={c.name: c.type for c in ds.columns}, warnings=warnings)
    cluster = None
    if keys is not None:
        groups = keys[mask]
        if method == "fe":
            ctx.entities = groups
        else:
            codes = np.unique(groups, return_inverse=True)[1]
            count = int(codes.max()) + 1
            if count < 2:
                return _error("err.oneCluster")
            if count < MIN_CLUSTERS:
                warnings.append(message("warn.fewClusters", count=count))
            ctx.clusters, cluster = codes, {"name": group_name, "count": count}
    if instruments:
        ctx.instruments = np.column_stack([p["values"][mask] for p in instruments])
        ctx.instrument_names = [p["name"] for p in instruments]

    try:
        if method == "ologit":
            result = fit_ordered(ctx, len(outcome.levels))
        elif method == "mlogit":
            result = fit_multinomial(ctx, outcome.levels)
        else:
            result = RUNNERS[method](ctx)
    except (np.linalg.LinAlgError, ValueError) as error:
        logger.warning("model %s failed: %s", method, error)
        return _error("err.singular")
    if "error" in result:
        return result

    return {
        "method": method, "family": family, "log": use_log, "n": n, "k": k, "total_rows": ds.row_count,
        "y": {"name": outcome.name, "type": outcome.type, "levels": outcome.levels},
        "warnings": ctx.warnings, "dropped": dropped + result.pop("dropped", []), "cluster": cluster,
        "ratio_label": None, "checks": [], "joint_tests": [], "robust": False, "lpm": False,
        **result,
    }
