"""More estimators, so the list covers the estimation commands of Stata:
feasible WLS, Newey–West OLS, AR(1) GLS, robust M-regression, GLMs with a log link (Gaussian, Gamma, inverse Gaussian),
fractional logit, beta regression, Tobit, random effects, between effects, first differences, complementary log-log,
generalized Poisson and the zero-inflated count models. Every function returns the same result shape as the core
estimators (rows, se_type, fit, plot) and reads the data through the same Context."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import GeneralizedPoisson
from statsmodels.othermod.betareg import BetaModel

from app.regression.diagnostics import message
from app.regression.estimators.common import Context, attach_cov, information, rows_from_arrays, scaled_design, thin
from app.regression.estimators.likelihood import _attach_vif, _fit
from app.regression.estimators.linear import _attach_vif as _attach_vif_linear

Z95 = stats.norm.ppf(0.975)


def _linear_output(ctx: Context, rows: list[dict], *, fit: dict, se_type: str, fitted, resid, robust: bool = False, cov=None, **more) -> dict:
    _attach_vif_linear(rows, ctx.X, ctx.warnings)
    fit = {"rmse": float(np.sqrt(np.mean(np.asarray(resid) ** 2))), **fit}
    out = {"rows": rows, "se_type": se_type, "robust": robust, "fit": fit,
           "plot": {"actual": thin(np.asarray(fitted) + np.asarray(resid)), "fitted": thin(fitted), "resid": thin(resid)}, **more}
    return attach_cov(out, rows, cov) if cov is not None else out


def _cov_of(result, scale: np.ndarray, offset: int = 0) -> np.ndarray:
    """Covariance of the first len(scale) coefficients of a statsmodels result, mapped back to the original units."""
    k = len(scale)
    return np.asarray(result.cov_params())[offset:offset + k, offset:offset + k] / np.outer(scale, scale)


def _scaled_rows(ctx: Context, result, scale: np.ndarray, *, z: bool = False) -> list[dict]:
    """Coefficient rows from a fit on the scaled matrix [1, X/scale] (statsmodels result with params/bse/pvalues)."""
    params, bse = np.asarray(result.params)[:len(scale)] / scale, np.asarray(result.bse)[:len(scale)] / scale
    stat = params / bse
    pvalues = 2 * stats.norm.sf(np.abs(stat)) if z else np.asarray(result.pvalues)[:len(scale)]
    if z:
        ci = np.column_stack([params - Z95 * bse, params + Z95 * bse])
    else:
        ci = np.asarray(result.conf_int(0.05))[:len(scale)] / scale[:, None]
    return rows_from_arrays(ctx, params, bse, stat, pvalues, ci, sd_y=float(np.std(ctx.y, ddof=1)))


def _corr2(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1] ** 2)


# ------------------------------------------------------------------ linear variants

def fit_wls(ctx: Context) -> dict:
    """Feasible WLS: weights come from a regression of log(squared OLS residuals) on the predictors."""
    X, scale = scaled_design(ctx.X)
    first = sm.OLS(ctx.y, X).fit()
    aux = sm.OLS(np.log(np.maximum(np.asarray(first.resid) ** 2, 1e-12)), X).fit()
    weights = np.exp(-np.asarray(aux.fittedvalues))
    weights = weights / weights.mean()
    result = sm.WLS(ctx.y, X, weights=weights).fit()
    ctx.warnings.append(message("warn.wlsWeights"))
    rows = _scaled_rows(ctx, result, scale)
    fitted = np.asarray(result.fittedvalues)
    return _linear_output(ctx, rows, fit={"r2": float(result.rsquared), "adj": float(result.rsquared_adj), **information(result.llf, X.shape[1], ctx.n)},
                          se_type="classic", fitted=fitted, resid=ctx.y - fitted, cov=_cov_of(result, scale))


def fit_olshac(ctx: Context) -> dict:
    X, scale = scaled_design(ctx.X)
    lags = max(1, int(4 * (ctx.n / 100) ** (2 / 9)))                       # Newey–West rule of thumb
    result = sm.OLS(ctx.y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags}, use_t=True)
    ctx.warnings.append(message("warn.hacOrder", lags=lags))
    rows = _scaled_rows(ctx, result, scale)
    fitted = np.asarray(result.fittedvalues)
    return _linear_output(ctx, rows, fit={"r2": float(result.rsquared), "adj": float(result.rsquared_adj), "lags": lags, **information(result.llf, X.shape[1], ctx.n)},
                          se_type="hac", fitted=fitted, resid=ctx.y - fitted, robust=True, cov=_cov_of(result, scale))


def fit_glsar(ctx: Context) -> dict:
    X, scale = scaled_design(ctx.X)
    model = sm.GLSAR(ctx.y, X, rho=1)
    result = model.iterative_fit(maxiter=10)
    rho = float(np.atleast_1d(model.rho)[0])
    ctx.warnings.append(message("warn.arOrder", rho=f"{rho:.2f}"))
    rows = _scaled_rows(ctx, result, scale)
    fitted = np.asarray(X @ np.asarray(result.params))
    return _linear_output(ctx, rows, fit={"r2": float(result.rsquared), "adj": float(result.rsquared_adj), "rho": rho, **information(result.llf, X.shape[1], ctx.n)},
                          se_type="classic", fitted=fitted, resid=ctx.y - fitted, cov=_cov_of(result, scale))


def fit_rlm(ctx: Context) -> dict:
    """Huber M-estimator: downweights outliers instead of letting them pull the line (Stata's rreg)."""
    X, scale = scaled_design(ctx.X)
    result = sm.RLM(ctx.y, X, M=sm.robust.norms.HuberT()).fit()
    rows = _scaled_rows(ctx, result, scale, z=True)
    fitted = np.asarray(result.fittedvalues)
    return _linear_output(ctx, rows, fit={"r2": _corr2(ctx.y, fitted), "scale": float(result.scale)}, se_type="classic", fitted=fitted, resid=ctx.y - fitted, cov=_cov_of(result, scale))


# ------------------------------------------------------------------ GLMs and limited outcomes

def fit_glm_log(ctx: Context, kind: str) -> dict:
    """Gaussian / Gamma / inverse Gaussian with a log link: coefficients are proportional effects."""
    family = {"gausslog": sm.families.Gaussian, "gamma": sm.families.Gamma, "invgauss": sm.families.InverseGaussian}[kind](sm.families.links.Log())
    X, scale = scaled_design(ctx.X)
    result = sm.GLM(ctx.y, X, family=family).fit(cov_type="HC1" if ctx.spec.robust else "nonrobust", maxiter=200)
    rows = _scaled_rows(ctx, result, scale, z=True)
    fitted = np.asarray(result.mu)
    deviance_r2 = 1 - float(result.deviance) / float(result.null_deviance) if result.null_deviance else 0.0
    ctx.warnings.append(message("warn.logLink"))
    return _linear_output(ctx, rows, fit={"r2": deviance_r2, **information(result.llf, X.shape[1], ctx.n)}, se_type="robust" if ctx.spec.robust else "classic",
                          fitted=fitted, resid=ctx.y - fitted, robust=ctx.spec.robust, log=True, cov=_cov_of(result, scale))


def fit_fractional(ctx: Context) -> dict:
    """Fractional logit (Papke–Wooldridge): a proportion between 0 and 1 modelled with a logit mean and robust errors."""
    X, scale = scaled_design(ctx.X)
    result = sm.GLM(ctx.y, X, family=sm.families.Binomial()).fit(cov_type="HC1", maxiter=200)
    rows = _scaled_rows(ctx, result, scale, z=True)
    fitted = np.asarray(result.mu)
    return _linear_output(ctx, rows, fit={"r2": _corr2(ctx.y, fitted)}, se_type="robust", fitted=fitted, resid=ctx.y - fitted, robust=True, cov=_cov_of(result, scale))


def fit_beta(ctx: Context) -> dict:
    X, scale = scaled_design(ctx.X)
    result = _fit(BetaModel(ctx.y, X), ctx, maxiter=500)
    if not np.all(np.isfinite(np.asarray(result.params))):
        return {"error": message("err.noConverge")}
    rows = _scaled_rows(ctx, result, scale, z=True)
    fitted = np.asarray(result.predict())
    return _linear_output(ctx, rows, fit={"r2": _corr2(ctx.y, fitted), **information(result.llf, X.shape[1] + 1, ctx.n)}, se_type="classic", fitted=fitted, resid=ctx.y - fitted, cov=_cov_of(result, scale))


class _Tobit(GenericLikelihoodModel):
    """Normal regression with the outcome piled up (left-censored) at `left`."""

    def __init__(self, endog, exog, left, **kwargs):
        super().__init__(endog, exog, **kwargs)
        self.left = left

    def nloglikeobs(self, params):
        beta, sigma = params[:-1], np.exp(params[-1])
        xb = self.exog @ beta
        censored = self.endog <= self.left
        ll = np.where(censored, stats.norm.logcdf((self.left - xb) / sigma), stats.norm.logpdf((self.endog - xb) / sigma) - np.log(sigma))
        return -ll

    def fit(self, start_params=None, maxiter=2000, **kwargs):
        return super().fit(start_params=start_params, method="bfgs", maxiter=maxiter, disp=0, **kwargs)


def fit_tobit(ctx: Context) -> dict:
    left = float(np.min(ctx.y))
    share = float(np.mean(ctx.y <= left))
    if share < 0.02:
        return {"error": message("err.tobitNoCensoring")}
    X, scale = scaled_design(ctx.X)
    start = sm.OLS(ctx.y, X).fit()
    start_params = np.append(np.asarray(start.params), np.log(np.std(start.resid)))
    result = _Tobit(ctx.y, X, left).fit(start_params=start_params)
    if not np.all(np.isfinite(np.asarray(result.params))):
        return {"error": message("err.noConverge")}
    if not result.mle_retvals.get("converged", True):
        ctx.warnings.append(message("warn.noConverge"))
    k = X.shape[1]
    params, bse = np.asarray(result.params)[:k] / scale, np.asarray(result.bse)[:k] / scale
    z = params / bse
    rows = rows_from_arrays(ctx, params, bse, z, 2 * stats.norm.sf(np.abs(z)), np.column_stack([params - Z95 * bse, params + Z95 * bse]),
                            sd_y=float(np.std(ctx.y, ddof=1)))
    fitted = np.asarray(X @ np.asarray(result.params)[:k])
    ctx.warnings.append(message("warn.tobit", share=f"{100 * share:.0f}", limit=f"{left:g}"))
    fit = {"r2": _corr2(ctx.y, fitted), "sigma": float(np.exp(result.params[-1])), "censored": share, **information(result.llf, k + 1, ctx.n)}
    return _linear_output(ctx, rows, fit=fit, se_type="classic", fitted=fitted, resid=ctx.y - fitted, cov=_cov_of(result, scale))


# ------------------------------------------------------------------ panel data (linearmodels)

def _panel_input(ctx: Context, constant: bool):
    entities = pd.Series(ctx.entities)
    groups = entities.nunique()
    if groups < 3:
        return None, None, {"error": message("err.feFewGroups")}
    time = ctx.time_rank if ctx.time_rank is not None else entities.groupby(entities).cumcount().to_numpy()
    index = pd.MultiIndex.from_arrays([entities.to_numpy(), np.asarray(time)], names=["entity", "time"])
    names = [p["name"] for p in ctx.predictors]
    exog = pd.DataFrame(ctx.X, index=index, columns=names)
    if constant:
        exog.insert(0, "const", 1.0)
    return pd.Series(ctx.y, index=index, name="y"), exog, {"groups": int(groups)}


def _panel_result(ctx: Context, result, r2: float, extra: dict, *, constant: bool) -> dict:
    names = [p["name"] for p in ctx.predictors]
    order = (["const"] if constant else []) + [n for n in names if n in result.params.index]
    kept = [j for j, n in enumerate(names) if n in result.params.index]
    dropped = [n for n in names if n not in result.params.index]
    ctx.predictors = [ctx.predictors[j] for j in kept]
    ctx.X = ctx.X[:, kept]
    ci = result.conf_int()
    ci_arr = np.column_stack([ci.loc[order, "lower"], ci.loc[order, "upper"]])
    rows = rows_from_arrays(ctx, result.params[order], result.std_errors[order], result.tstats[order], result.pvalues[order], ci_arr,
                            constant=constant, sd_y=float(np.std(ctx.y, ddof=1)))
    fitted = np.asarray(result.fitted_values).ravel()
    resid = np.asarray(result.resids).ravel()
    rmse = float(np.sqrt(np.mean(resid**2)))
    if len(fitted) != len(resid):                       # between effects / first differences: residuals live at another level
        resid = ctx.y - fitted[: len(ctx.y)] if len(fitted) >= len(ctx.y) else resid
        fitted = fitted[: len(resid)]
    return attach_cov({"rows": rows, "se_type": "cluster", "dropped": dropped, "fit": {"r2": r2, "rmse": rmse, **extra},
                       "plot": {"actual": thin(fitted + resid), "fitted": thin(fitted), "resid": thin(resid)}}, rows, result.cov.loc[order, order].to_numpy())


def fit_random_effects(ctx: Context) -> dict:
    from linearmodels.panel import RandomEffects

    y, exog, info = _panel_input(ctx, True)
    if y is None:
        return info
    result = RandomEffects(y, exog).fit(cov_type="clustered", cluster_entity=True, debiased=True)
    ctx.warnings.append(message("warn.reAssumption"))
    return _panel_result(ctx, result, float(result.rsquared_overall), {"groups": info["groups"]}, constant=True)


def fit_between(ctx: Context) -> dict:
    from linearmodels.panel import BetweenOLS

    y, exog, info = _panel_input(ctx, True)
    if y is None:
        return info
    result = BetweenOLS(y, exog).fit(cov_type="unadjusted", debiased=True)
    ctx.warnings.append(message("warn.betweenMeans", groups=info["groups"]))
    return _panel_result(ctx, result, float(result.rsquared), {"groups": info["groups"]}, constant=True)


def fit_first_difference(ctx: Context) -> dict:
    from linearmodels.panel import FirstDifferenceOLS

    y, exog, info = _panel_input(ctx, False)
    if y is None:
        return info
    result = FirstDifferenceOLS(y, exog).fit(cov_type="clustered", cluster_entity=True, debiased=True)
    ctx.warnings.append(message("warn.fdOrder"))
    return _panel_result(ctx, result, float(result.rsquared), {"groups": info["groups"]}, constant=False)


# ------------------------------------------------------------------ binary: complementary log-log

def fit_cloglog(ctx: Context) -> dict:
    events = float(ctx.y.sum())
    if events < 5 or ctx.n - events < 5:
        return {"error": message("err.rareOutcome")}
    X, scale = scaled_design(ctx.X)
    result = _fit_glm_binomial(ctx, X)
    rows = _scaled_rows(ctx, result, scale, z=True)
    _attach_vif(rows, ctx.X, ctx.warnings)
    mu = np.asarray(result.mu)
    slope = float(np.mean(-np.log1p(-np.clip(mu, 0, 1 - 1e-12)) * (1 - mu)))        # dp/d(eta) = -(1-p)ln(1-p), averaged over rows
    for row in (r for r in rows if r["meta"]):
        row["effect"] = float(row["b"] * slope)
    llf, llnull = float(result.llf), float(result.llnull)
    lr = 2 * (llf - llnull)
    df = X.shape[1] - 1
    fit = {"lr": lr, "df1": df, "pLR": float(stats.chi2.sf(lr, df)), "pseudo": 1 - llf / llnull, **information(llf, X.shape[1], ctx.n)}
    fpr, tpr, _ = roc_curve(ctx.y, mu)
    step = max(1, len(fpr) // 150)
    fit.update(acc=float(np.mean((mu >= 0.5) == ctx.y)), base=max(events, ctx.n - events) / ctx.n, auc=float(roc_auc_score(ctx.y, mu)),
               events=int(events), nonEvents=int(ctx.n - events))
    return attach_cov({"rows": rows, "se_type": "classic", "ratio_label": None, "fit": fit,
                       "roc": [[float(a), float(b)] for a, b in zip(fpr[::step], tpr[::step], strict=True)] + [[1.0, 1.0]]}, rows, _cov_of(result, scale))


def _fit_glm_binomial(ctx: Context, X: np.ndarray):
    import warnings

    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    family = sm.families.Binomial(link=sm.families.links.CLogLog())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sm.GLM(ctx.y, X, family=family).fit(maxiter=300)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        ctx.warnings.append(message("warn.noConverge"))
    return result


# ------------------------------------------------------------------ counts: generalized Poisson, ZIP, ZINB

def fit_count_extra(ctx: Context, kind: str) -> dict:
    X, scale = scaled_design(ctx.X)
    k = X.shape[1]
    ones = np.ones((ctx.n, 1))
    if kind == "genpoisson":
        model, offset = GeneralizedPoisson(ctx.y, X, p=1), 0
    elif kind == "zip":
        model, offset = ZeroInflatedPoisson(ctx.y, X, exog_infl=ones, inflation="logit"), 1
    else:
        model, offset = ZeroInflatedNegativeBinomialP(ctx.y, X, exog_infl=ones, inflation="logit", p=2), 1
    result = _fit(model, ctx, method="bfgs", maxiter=3000)
    if not np.all(np.isfinite(np.asarray(result.params))) or not np.isfinite(result.llf):
        return {"error": message("err.noConverge")}
    params = np.asarray(result.params)[offset:offset + k] / scale
    bse = np.asarray(result.bse)[offset:offset + k] / scale
    z = params / bse
    rows = rows_from_arrays(ctx, params, bse, z, 2 * stats.norm.sf(np.abs(z)), np.column_stack([params - Z95 * bse, params + Z95 * bse]))
    for row in rows:
        if row["meta"]:
            row.update(ratio=float(np.exp(row["b"])), ratioLo=float(np.exp(row["lo"])), ratioHi=float(np.exp(row["hi"])))
    _attach_vif(rows, ctx.X, ctx.warnings)
    llf = float(result.llf)
    llnull = float(sm.Poisson(ctx.y, np.ones((ctx.n, 1))).fit(disp=0).llf)
    lr = max(2 * (llf - llnull), 0.0)
    df = k - 1
    parameters = len(np.asarray(result.params))
    fit = {"lr": lr, "df1": df, "pLR": float(stats.chi2.sf(lr, df)), "pseudo": 1 - llf / llnull, **information(llf, parameters, ctx.n)}
    if kind != "zip":
        fit["alpha"] = float(np.asarray(result.params)[-1])
    if offset:
        ctx.warnings.append(message("warn.zeroInflation"))
    return attach_cov({"rows": rows, "se_type": "classic", "ratio_label": "IRR", "fit": fit}, rows, _cov_of(result, scale, offset))
