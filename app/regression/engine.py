"""`fit_model(dataset, spec)` — the single entry point for every regression.

It prepares the data (predictors, dummies, terms, complete rows, collinearity), runs the chosen estimator
and returns one JSON-safe result shape for the pages, exports and cache:
  {method, family, y, n, k, total_rows, rows, fit, se_type, cluster, warnings, dropped, checks, joint_tests, plot, ...}
or {"error": message}. Messages are {"key", "params"} and are translated when rendered.
"""

import logging

import numpy as np
import pandas as pd

from app.datasets.timeaxis import time_values
from app.datasets.typing import TypedDataset
from app.regression.design import build_predictors, build_terms, complete_rows, dependent_columns
from app.regression.diagnostics import MIN_CLUSTERS, MIN_ROWS_PER_PREDICTOR, message
from app.regression import panel
from app.regression.estimators import extra
from app.regression.estimators.common import Context
from app.regression.estimators.likelihood import fit_glm, fit_multinomial, fit_ordered
from app.regression.estimators.linear import fit_fixed_effects, fit_iv, fit_ols, fit_quantile
from app.regression.estimators import timeseries
from app.regression.estimators.penalized import fit_penalized
from app.regression.estimators.weighted import fit_weighted
from app.regression.methods import CLUSTER_METHODS, ENTITY_METHODS, IV_METHODS, LOG_METHODS, METHODS, ORDER_METHODS, WEIGHT_METHODS, default_method
from app.regression.spec import ModelSpec

logger = logging.getLogger(__name__)
ROBUST_DEFAULT_N = 50          # OLS uses robust (HC1) standard errors from this many observations unless the user chooses classical

RUNNERS = {
    "ols": fit_ols, "quantile": fit_quantile, "fe": fit_fixed_effects, "iv": fit_iv,
    "lasso": lambda c: fit_penalized(c, "lasso"), "ridge": lambda c: fit_penalized(c, "ridge"), "enet": lambda c: fit_penalized(c, "enet"),
    "logit": lambda c: fit_glm(c, "logit"), "probit": lambda c: fit_glm(c, "probit"),
    "poisson": lambda c: fit_glm(c, "poisson"), "negbin": lambda c: fit_glm(c, "negbin"),
    "wls": extra.fit_wls, "olshac": extra.fit_olshac, "glsar": extra.fit_glsar, "rlm": extra.fit_rlm,
    "gausslog": lambda c: extra.fit_glm_log(c, "gausslog"), "gamma": lambda c: extra.fit_glm_log(c, "gamma"),
    "invgauss": lambda c: extra.fit_glm_log(c, "invgauss"), "fraclogit": extra.fit_fractional, "beta": extra.fit_beta, "tobit": extra.fit_tobit,
    "re": extra.fit_random_effects, "be": extra.fit_between, "fd": extra.fit_first_difference,
    "liml": lambda c: fit_iv(c, "liml"), "gmm": lambda c: fit_iv(c, "gmm"),
    "cloglog": extra.fit_cloglog,
    "genpoisson": lambda c: extra.fit_count_extra(c, "genpoisson"), "zip": lambda c: extra.fit_count_extra(c, "zip"),
    "zinb": lambda c: extra.fit_count_extra(c, "zinb"),
    "arima": timeseries.fit_arima, "var": timeseries.fit_var, "ardl": timeseries.fit_ardl, "ecm": lambda c: timeseries.fit_ardl(c, True),
}


def resolve_method(ds: TypedDataset, spec: ModelSpec) -> str | None:
    outcome = ds.column(spec.y)
    if outcome is None or not outcome.usable:
        return None
    if spec.method in METHODS:
        return spec.method              # the user's choice stands; fit_model explains it if it does not fit the outcome
    return default_method(outcome)


def _group_keys(ds: TypedDataset, name: str | None) -> np.ndarray | None:
    """String key per row for an entity/cluster column (None where missing)."""
    if not name or name not in ds.frame.columns:
        return None
    return np.array([None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in ds.frame[name].tolist()], dtype=object)


def _error(key: str, **params) -> dict:
    return {"error": message(key, **params)}


def fit_model(ds: TypedDataset, spec: ModelSpec, keep: dict | None = None) -> dict:
    """Fit the model. When `keep` is a dict it receives the prepared design (context, instruments, flags) for the script export."""
    outcome = ds.column(spec.y)
    method = resolve_method(ds, spec)
    if outcome is None or method is None:
        return _error("err.notUsable")
    if not METHODS[method].applies(ds, outcome):
        return _error("err.methodMismatch")
    if method in ENTITY_METHODS and not spec.entity:
        return _error("err.needEntity")
    if method in IV_METHODS and not spec.inst:
        return _error("err.needInstruments")
    weight_column = ds.column(spec.weight) if spec.weight else None
    if spec.weight and (weight_column is None or weight_column.type not in ("numeric", "constant") or spec.weight not in ds.numeric):
        return _error("err.weightColumn")
    if spec.weight and method not in WEIGHT_METHODS:
        return _error("err.weightMethod")

    columns = [c for c in (ds.column(n) for n in spec.x) if c and c.usable and c.name != outcome.name]
    instrument_columns = [c for c in (ds.column(n) for n in spec.inst) if c and c.usable] if method in IV_METHODS else []
    if method in IV_METHODS:
        columns = [c for c in columns if c.name not in spec.inst]
    numeric_like = {c.name: c for c in columns if c.type in ("numeric", "ordinal", "binary")}
    squares = [numeric_like[n] for n in spec.sq if n in numeric_like and numeric_like[n].type != "binary"]
    interaction = (numeric_like[spec.ia], numeric_like[spec.ib]) if spec.ia in numeric_like and spec.ib in numeric_like and spec.ia != spec.ib else None
    predictors = build_predictors(ds, columns, outcome) + build_terms(ds, squares, interaction)
    if not predictors:
        return _error("err.noPredictors")

    # outcome as numbers: category index for ordered/multinomial models
    if method in ("ologit", "oprobit", "mlogit"):
        codes = pd.Categorical(ds.categories[outcome.name], categories=outcome.levels).codes
        y_all = np.where(codes < 0, np.nan, codes.astype(float))
    else:
        y_all = ds.numeric[outcome.name]
    instruments = build_predictors(ds, instrument_columns, outcome)
    group_name = spec.entity if method in ENTITY_METHODS else spec.cluster if method in CLUSTER_METHODS else None
    keys = _group_keys(ds, group_name)
    group_flag = None if keys is None else np.array([np.nan if k is None else 1.0 for k in keys])

    time_all = time_values(ds, spec.time) if spec.time else None
    weight_all = ds.numeric[spec.weight] if spec.weight else None
    if weight_all is not None:
        weight_all = np.where(weight_all > 0, weight_all, np.nan)           # a zero or negative weight drops the row
    entity_all = keys if method in ENTITY_METHODS else (_group_keys(ds, spec.entity) if spec.entity and time_all is not None else None)
    entity_flag = None if entity_all is None or entity_all is keys else np.array([np.nan if k is None else 1.0 for k in entity_all])
    mask = complete_rows([y_all, *(p["values"] for p in predictors), *(p["values"] for p in instruments),
                          *([group_flag] if group_flag is not None else []), *([time_all] if time_all is not None else []),
                          *([entity_flag] if entity_flag is not None else []), *([weight_all] if weight_all is not None else [])])
    warnings: list[dict] = []
    order = None
    structure = None
    if time_all is not None or method in ENTITY_METHODS:
        structure = panel.structure(entity_all[mask] if entity_all is not None else None, time_all[mask] if time_all is not None else None)
        if not structure.ok:
            return _error("err.duplicatePeriod", count=structure.duplicates)
        order = structure.order

    def take(values: np.ndarray) -> np.ndarray:
        """Rows used by the model, in (entity, time) order when a time variable or entity is given."""
        picked = values[mask]
        return picked[order] if order is not None else picked

    if method in ORDER_METHODS and time_all is None:
        warnings.append(message("warn.rowOrderAssumed"))
    y = take(y_all)
    family = METHODS[method].family

    use_log = spec.log and method in LOG_METHODS and outcome.type != "binary"
    if use_log:
        if np.any(y <= 0):
            return _error("err.logPositive")
        y = np.log(y)

    X = np.column_stack([take(p["values"]) for p in predictors])
    dropped: list[str] = []
    if method not in ("fe", "re", "be", "fd"):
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

    if method == "ols" and spec.robust is None:           # Wooldridge's advice: robust errors by default once the sample is not tiny
        spec = spec.model_copy(update={"robust": n >= ROBUST_DEFAULT_N})
    ctx = Context(spec=spec, outcome=outcome, y=y, X=X, predictors=predictors,
                  column_types={c.name: c.type for c in ds.columns}, warnings=warnings)
    if structure is not None and method in ENTITY_METHODS:
        ctx.time_rank = structure.time_rank
        if structure.time_given and (not structure.balanced or structure.gaps):
            warnings.append(message("warn.unbalancedPanel", entities=structure.entities, periods=structure.periods))
    if weight_all is not None:
        ctx.weights = take(weight_all)
        ctx.weights = ctx.weights / ctx.weights.mean()                      # scale does not matter; mean 1 keeps numbers well behaved
        warnings.append(message("warn.weightsPweight"))
    cluster = None
    if keys is not None:
        groups = take(keys)
        if method in ENTITY_METHODS:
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
        ctx.instruments = np.column_stack([take(p["values"]) for p in instruments])
        ctx.instrument_names = [p["name"] for p in instruments]

    if keep is not None:
        keep.update(method=method, use_log=use_log, cluster=cluster, outcome=outcome.name, y=ctx.y.copy(), X=ctx.X.copy(),
                    names=[p["name"] for p in ctx.predictors], entities=None if ctx.entities is None else ctx.entities.copy(),
                    time_rank=None if ctx.time_rank is None else ctx.time_rank.copy(), clusters=None if ctx.clusters is None else ctx.clusters.copy(),
                    instruments=None if ctx.instruments is None else ctx.instruments.copy(), instrument_names=list(ctx.instrument_names),
                    sources={p["name"]: p["meta"] for p in ctx.predictors}, weights=None if ctx.weights is None else ctx.weights.copy(),
                    levels=list(outcome.levels))
    try:
        if method == "ologit":
            result = fit_ordered(ctx, len(outcome.levels))
        elif method == "oprobit":
            result = fit_ordered(ctx, len(outcome.levels), "probit")
        elif method == "mlogit":
            result = fit_multinomial(ctx, outcome.levels)
        elif ctx.weights is not None and method in ("logit", "probit", "poisson"):
            result = fit_weighted(ctx, method)
        else:
            result = RUNNERS[method](ctx)
    except (np.linalg.LinAlgError, ValueError) as error:
        logger.warning("model %s failed: %s", method, error)
        return _error("err.singular")
    if "error" in result:
        return result
    cov = result.pop("_cov", None)
    cov_names = result.pop("_cov_names", None)

    return {
        "cov": None if cov is None else cov.tolist(), "cov_names": cov_names,
        "method": method, "family": family, "log": use_log, "n": n, "k": k, "total_rows": ds.row_count,
        "y": {"name": outcome.name, "type": outcome.type, "levels": outcome.levels},
        "warnings": ctx.warnings, "dropped": dropped + result.pop("dropped", []), "cluster": cluster,
        "ratio_label": None, "checks": [], "joint_tests": [], "robust": False, "lpm": False,
        **result,
    }
