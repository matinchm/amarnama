"""Time-series estimators: ARIMA with exogenous regressors, VAR, ARDL and its error-correction form (with the bounds test).

They read the rows in time order (the engine sorts by the time variable first) and return the usual result shape.
The outcome is `y`; the chosen predictors are the exogenous regressors (ARIMA, ARDL, ECM) or the other variables of the
system (VAR, where the reported equation is the one for `y`)."""

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from app.regression.diagnostics import message
from app.regression.estimators.common import Context, coefficient_row, information, thin

MAX_ORDER = 2
Z95 = stats.norm.ppf(0.975)


def _pct_r2(actual: np.ndarray, resid: np.ndarray) -> float:
    total = float(np.var(actual))
    return float(1 - np.var(resid) / total) if total > 0 else 0.0


def _row(name: str, meta, b, se, p, lo, hi, *, sd_x: float = 0.0, sd_y: float = 1.0) -> dict:
    z = b / se if se and np.isfinite(se) and se != 0 else float("nan")
    return coefficient_row(name=name, meta=meta, b=b, se=se, stat=z, p=p, lo=lo, hi=hi, sd_x=sd_x, sd_y=sd_y)


def _term_meta(label: str) -> dict:
    return {"kind": "term", "source": label}


def _quiet():
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    warnings.simplefilter("ignore")
    return ctx


# ------------------------------------------------------------------ ARIMA(p, d, q) with exogenous regressors

def fit_arima(ctx: Context) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    d = int(ctx.spec.diff or 0)
    scale = np.sqrt(np.mean(ctx.X**2, axis=0))
    scale = np.where(scale == 0, 1.0, scale)
    X = ctx.X / scale
    trend = "c" if d == 0 else "n"
    auto = ctx.spec.ar is None and ctx.spec.ma is None
    top = MAX_ORDER if ctx.n <= 2000 else 1
    grid = list(itertools.product(range(top + 1), range(top + 1))) if auto else [(ctx.spec.ar or 0, ctx.spec.ma or 0)]
    best = None
    guard = _quiet()
    try:
        for p, q in grid:
            try:
                result = SARIMAX(ctx.y, exog=X, order=(p, d, q), trend=trend).fit(disp=False, maxiter=200)
            except (np.linalg.LinAlgError, ValueError):
                continue
            if np.isfinite(result.aic) and (best is None or result.aic < best[0].aic):
                best = (result, p, q)
    finally:
        guard.__exit__(None, None, None)
    if best is None:
        return {"error": message("err.noConverge")}
    result, p, q = best
    params, bse, pvalues = np.asarray(result.params), np.asarray(result.bse), np.asarray(result.pvalues)
    ci = np.asarray(result.conf_int())
    sd_y = float(np.std(ctx.y, ddof=1))
    rows, i = [], 0
    if trend == "c":
        rows.append(_row("_cons", None, params[0], bse[0], pvalues[0], ci[0, 0], ci[0, 1]))
        i = 1
    for j, predictor in enumerate(ctx.predictors):
        k = i + j
        rows.append(_row(predictor["name"], predictor["meta"], params[k] / scale[j], bse[k] / scale[j], pvalues[k], ci[k, 0] / scale[j], ci[k, 1] / scale[j],
                         sd_x=float(np.std(ctx.X[:, j], ddof=1)), sd_y=sd_y))
    k = i + X.shape[1]
    for lag in range(1, p + 1):
        rows.append(_row(f"AR({lag})", _term_meta(f"AR({lag})"), params[k], bse[k], pvalues[k], ci[k, 0], ci[k, 1]))
        k += 1
    for lag in range(1, q + 1):
        rows.append(_row(f"MA({lag})", _term_meta(f"MA({lag})"), params[k], bse[k], pvalues[k], ci[k, 0], ci[k, 1]))
        k += 1
    resid = np.asarray(result.resid)[d:]
    actual = np.diff(ctx.y, d) if d else ctx.y
    lb = float(acorr_ljungbox(resid, lags=[min(10, max(2, len(resid) // 5))], return_df=True)["lb_pvalue"].iloc[0]) if len(resid) > 12 else 1.0
    if auto:
        ctx.warnings.append(message("warn.arimaAuto", order=f"({p},{d},{q})"))
    if lb < 0.05:
        ctx.warnings.append(message("warn.arimaResidual"))
    fitted = actual - resid
    return {"rows": rows, "se_type": "classic",
            "fit": {"r2": _pct_r2(actual, resid), "rmse": float(np.sqrt(np.mean(resid**2))), "order": f"({p},{d},{q})", "ljungBox": lb,
                    **information(float(result.llf), len(params), ctx.n)},
            "plot": {"actual": thin(actual), "fitted": thin(fitted), "resid": thin(resid)}}


# ------------------------------------------------------------------ VAR

def fit_var(ctx: Context) -> dict:
    from statsmodels.tsa.api import VAR

    names = [ctx.outcome.name, *[p["name"] for p in ctx.predictors]]
    safe = [f"v{i}" for i in range(len(names))]
    frame = pd.DataFrame(np.column_stack([ctx.y, ctx.X]), columns=safe)
    if ctx.n < 20 + 3 * len(safe):
        return {"error": message("err.fewRows", n=ctx.n, k=len(safe) * 3)}
    max_lag = max(1, min(int(ctx.spec.lags or 4), ctx.n // (3 * len(safe)) - 1, 8))
    guard = _quiet()
    try:
        model = VAR(frame)
        lags = int(ctx.spec.lags) if ctx.spec.lags else max(1, int(model.select_order(maxlags=max_lag).selected_orders.get("aic", 1)))
        result = model.fit(lags)
    finally:
        guard.__exit__(None, None, None)
    ci = result.params["v0"].to_frame("b")
    ci["se"] = result.stderr["v0"]
    ci["p"] = result.pvalues["v0"]
    rows = []
    for label in result.params.index:
        b, se, p = float(ci.loc[label, "b"]), float(ci.loc[label, "se"]), float(ci.loc[label, "p"])
        if label == "const":
            rows.append(_row("_cons", None, b, se, p, b - Z95 * se, b + Z95 * se))
            continue
        lag, var = label.split(".")[0], label.split(".")[1]
        pretty = f"{names[int(var[1:])]} (t−{lag[1:]})"
        rows.append(_row(pretty, _term_meta(pretty), b, se, p, b - Z95 * se, b + Z95 * se))
    resid = np.asarray(result.resid["v0"])
    actual = ctx.y[lags:]
    joint = []
    for j in range(1, len(safe)):
        test = result.test_causality("v0", [safe[j]], kind="f")
        joint.append({"name": f"{names[j]} → {names[0]}", "q": lags, "test": "F", "df2": int(test.df[1]), "stat": float(test.test_statistic), "p": float(test.pvalue)})
    stable = bool(result.is_stable())
    if not stable:
        ctx.warnings.append(message("warn.varUnstable"))
    ctx.warnings.append(message("warn.varEquation", y=names[0], lags=lags))
    fitted = actual - resid
    return {"rows": rows, "se_type": "classic", "joint_tests": joint,
            "fit": {"r2": _pct_r2(actual, resid), "rmse": float(np.sqrt(np.mean(resid**2))), "order": f"VAR({lags})", "stable": stable,
                    **information(float(result.llf), int(result.params.size), len(actual))},
            "plot": {"actual": thin(actual), "fitted": thin(fitted), "resid": thin(resid)}}


# ------------------------------------------------------------------ ARDL and its error-correction form

def _ardl(ctx: Context):
    from statsmodels.tsa.ardl import ARDL, ardl_select_order

    names = [p["name"] for p in ctx.predictors]
    exog = pd.DataFrame(ctx.X, columns=[f"x{j}" for j in range(len(names))])
    y = pd.Series(ctx.y, name="y")
    max_y = int(ctx.spec.lags or MAX_ORDER)
    max_x = int(ctx.spec.lags or MAX_ORDER)
    guard = _quiet()
    try:
        selected = ardl_select_order(y, max_y, exog, max_x, trend="c", ic="aic", glob=False)
        model = selected.model
        result = model.fit()
        return model, result, names, y, exog
    finally:
        guard.__exit__(None, None, None)


def _bounds(result, y, exog) -> dict | None:
    """The unrestricted ECM of the selected ARDL and, when it can be computed, the bounds test (case 3)."""
    from statsmodels.tsa.ardl import UECM

    try:
        uecm = UECM.from_ardl(result.model).fit()
    except ValueError:                                  # the selected ARDL has a regressor with no lag; an ECM needs at least one
        try:
            ar = result.model.ar_lags
            lags = max(1, max(ar) if ar else 1)
            order = {name: max(1, max(v)) for name, v in result.model.dl_lags.items()}
            uecm = UECM(y, lags, exog, order, trend="c").fit()
        except (ValueError, KeyError, np.linalg.LinAlgError, AttributeError):
            return None
    except (KeyError, np.linalg.LinAlgError, AttributeError):
        return None
    out = {"uecm": uecm, "F": None}
    try:
        test = uecm.bounds_test(case=3)
        low, high = float(test.crit_vals.loc[95, "lower"]), float(test.crit_vals.loc[95, "upper"])
        stat = float(test.stat)
        out |= {"F": stat, "lower": low, "upper": high, "verdict": "cointegrated" if stat > high else "none" if stat < low else "inconclusive"}
    except (ValueError, KeyError, np.linalg.LinAlgError, AttributeError):
        pass
    return out


def _pretty(label: str, names: list[str], outcome: str) -> str:
    base, _, lag = label.partition(".L")
    base = outcome if base == "y" else names[int(base[1:])] if base.startswith("x") and base[1:].isdigit() else base
    return f"{base} (t−{lag})" if lag and lag != "0" else base


def fit_ardl(ctx: Context, error_correction: bool = False) -> dict:
    model, result, names, y, exog = _ardl(ctx)
    bounds = _bounds(result, y, exog)
    outcome = ctx.outcome.name
    if error_correction:
        if bounds is None:
            return {"error": message("err.noConverge")}
        result = bounds["uecm"]
    params, bse = np.asarray(result.params), np.asarray(result.bse)
    pvalues = np.asarray(result.pvalues)
    ci = np.asarray(result.conf_int())
    rows = []
    for label, b, se, p, (lo, hi) in zip(result.params.index, params, bse, pvalues, ci, strict=True):
        if label == "const":
            rows.append(_row("_cons", None, b, se, p, lo, hi))
            continue
        pretty = _pretty(str(label).replace("D.", "Δ"), names, outcome) if not error_correction else _pretty_ecm(str(label), names, outcome)
        rows.append(_row(pretty, _term_meta(pretty), b, se, p, lo, hi))
    resid = np.asarray(result.resid)
    lags_used = result.model.ar_lags
    actual = ctx.y[len(ctx.y) - len(resid):]
    order = f"ARDL({lags_used},{','.join(str(v) for v in result.model.dl_lags.values())})" if hasattr(result.model, "dl_lags") else "ARDL"
    if bounds and bounds["F"] is not None:
        ctx.warnings.append(message(f"warn.bounds.{bounds['verdict']}", F=f"{bounds['F']:.2f}", lower=f"{bounds['lower']:.2f}", upper=f"{bounds['upper']:.2f}"))
    fit = {"r2": _pct_r2(actual, resid), "rmse": float(np.sqrt(np.mean(resid**2))), "order": order, **information(float(result.llf), len(params), len(resid))}
    if bounds and bounds["F"] is not None:
        fit["boundsF"], fit["boundsLower"], fit["boundsUpper"] = bounds["F"], bounds["lower"], bounds["upper"]
    fitted = actual - resid
    return {"rows": rows, "se_type": "classic", "fit": fit, "plot": {"actual": thin(actual), "fitted": thin(fitted), "resid": thin(resid)}}


def _pretty_ecm(label: str, names: list[str], outcome: str) -> str:
    delta = label.startswith("D.")
    core = label[2:] if delta else label
    core = core.replace(".L1", "").replace(".L", " (t−") + (")" if ".L" in label and not label.endswith(".L1") else "")
    mapped = core
    for j, name in enumerate(names):
        mapped = mapped.replace(f"x{j}", name)
    mapped = mapped.replace("y", outcome, 1) if mapped.startswith("y") else mapped
    return f"Δ{mapped}" if delta else f"{mapped} (t−1)"
