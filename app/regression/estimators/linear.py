"""OLS (incl. the linear probability model), quantile regression, fixed effects and 2SLS."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS, IVGMM, IVLIML
from linearmodels.panel import PanelOLS
from statsmodels.stats.diagnostic import het_breuschpagan

from app.regression.diagnostics import MIN_CLUSTERS, VIF_LIMIT, joint_tests, message, ols_checks, vif
from app.regression.estimators.common import Context, attach_cov, coefficient_row, information, rows_from_arrays, scaled_design, thin


def _attach_vif(rows: list[dict], X: np.ndarray, warnings: list[dict]) -> float:
    values = vif(X)
    for row, v in zip((r for r in rows if r["meta"]), values, strict=False):
        row["vif"] = v
    if any(v > VIF_LIMIT for v in values):
        warnings.append(message("warn.vif"))
    return max(values) if values else 1.0


def fit_ols(ctx: Context) -> dict:
    lpm = ctx.outcome.type == "binary"                        # linear probability model: always heteroskedastic
    if lpm:
        ctx.spec = ctx.spec.model_copy(update={"robust": True})
        ctx.warnings.append(message("warn.lpm"))
    X, scale = scaled_design(ctx.X)                           # well-conditioned; coefficients are mapped back below
    weighted = ctx.weights is not None
    if weighted:                                              # probability weights: weighted least squares with the weighted sandwich
        ctx.spec = ctx.spec.model_copy(update={"robust": True})
    model = sm.WLS(ctx.y, X, weights=ctx.weights) if weighted else sm.OLS(ctx.y, X)
    if ctx.clusters is not None:
        result = model.fit(cov_type="cluster", cov_kwds={"groups": ctx.clusters}, use_t=True)   # df = G − 1
        se_type = "cluster"
    elif ctx.spec.robust:
        result = model.fit(cov_type="HC1", use_t=True)
        se_type = "robust"
    else:
        result = model.fit()
        se_type = "classic"

    sd_y = float(np.std(ctx.y, ddof=1))
    params, bse, cov = np.asarray(result.params) / scale, np.asarray(result.bse) / scale, np.asarray(result.cov_params()) / np.outer(scale, scale)
    rows = rows_from_arrays(ctx, params, bse, result.tvalues, result.pvalues, np.asarray(result.conf_int(0.05)) / scale[:, None], sd_y=sd_y)
    max_vif = _attach_vif(rows, ctx.X, ctx.warnings)

    bp_lm, bp_p, *_ = het_breuschpagan(result.resid, X)       # Koenker (studentized) version
    if bp_p < 0.05 and se_type == "classic":
        ctx.warnings.append(message("warn.heteroskedasticity"))
    inference_df = int(result.df_resid_inference) if getattr(result, "df_resid_inference", None) else int(result.df_resid)
    rmse = float(np.sqrt(result.mse_resid))
    return attach_cov({
        "rows": rows, "se_type": se_type, "lpm": lpm, "robust": se_type != "classic",
        "skewed": bool(abs(float(pd.Series(ctx.y).skew())) > 1.2),          # suggests trying log(Y)
        "fit": {"r2": float(result.rsquared), "adj": float(result.rsquared_adj), "F": float(result.fvalue), "pF": float(result.f_pvalue),
                "df1": int(result.df_model), "df2": inference_df, "rmse": rmse, "bp": {"lm": float(bp_lm), "p": float(bp_p)},
                **information(result.llf, X.shape[1], ctx.n)},
        "checks": ols_checks(n=ctx.n, k=X.shape[1], max_vif=max_vif, bp_p=float(bp_p), resid=np.asarray(result.resid), rmse=rmse),
        "joint_tests": joint_tests(ctx.predictors, ctx.column_types, params, cov, 1, inference_df),
        "plot": {"actual": thin(ctx.y), "fitted": thin(result.fittedvalues), "resid": thin(result.resid)},
    }, rows, cov)


def fit_quantile(ctx: Context) -> dict:
    X, scale = scaled_design(ctx.X)
    result = sm.QuantReg(ctx.y, X).fit(q=ctx.spec.tau, max_iter=5000)
    rows = rows_from_arrays(ctx, np.asarray(result.params) / scale, np.asarray(result.bse) / scale, result.tvalues, result.pvalues,
                            np.asarray(result.conf_int(0.05)) / scale[:, None],
                            sd_y=float(np.std(ctx.y, ddof=1)))
    _attach_vif(rows, ctx.X, ctx.warnings)
    cov = np.asarray(result.cov_params()) / np.outer(scale, scale)
    return attach_cov({"rows": rows, "se_type": "kernel", "fit": {"tau": ctx.spec.tau, "pseudo": float(result.prsquared)},
                       "plot": {"actual": thin(ctx.y), "fitted": thin(result.fittedvalues), "resid": thin(result.resid)}}, rows, cov)


def fit_fixed_effects(ctx: Context) -> dict:
    entities = pd.Series(ctx.entities)
    groups = entities.nunique()
    if groups < 3:
        return {"error": message("err.feFewGroups")}
    time = ctx.time_rank if ctx.time_rank is not None else entities.groupby(entities).cumcount().to_numpy()
    index = pd.MultiIndex.from_arrays([entities.to_numpy(), np.asarray(time)], names=["entity", "time"])
    names = [p["name"] for p in ctx.predictors]
    exog = pd.DataFrame(ctx.X, index=index, columns=names)
    dependent = pd.Series(ctx.y, index=index, name="y")
    result = PanelOLS(dependent, exog, entity_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)

    kept = [j for j, name in enumerate(names) if name in result.params.index]
    dropped = [names[j] for j in range(len(names)) if j not in kept]
    if dropped:
        ctx.warnings.append(message("warn.feDropped", names=", ".join(dropped)))
    if not kept:
        return {"error": message("err.feConstant")}
    ctx.warnings.append(message("warn.feCluster"))
    if groups < MIN_CLUSTERS:
        ctx.warnings.append(message("warn.fewClusters", count=groups))

    sd_y = float(np.std(ctx.y, ddof=1))
    ci = result.conf_int()
    rows = [coefficient_row(name=names[j], meta=ctx.predictors[j]["meta"], b=result.params[names[j]], se=result.std_errors[names[j]],
                            stat=result.tstats[names[j]], p=result.pvalues[names[j]], lo=ci.loc[names[j], "lower"], hi=ci.loc[names[j], "upper"],
                            sd_x=float(np.std(ctx.X[:, j], ddof=1)), sd_y=sd_y) for j in kept]
    ctx.predictors = [ctx.predictors[j] for j in kept]
    fitted = np.asarray(result.fitted_values).ravel()
    resid = np.asarray(result.resids).ravel()
    used = [names[j] for j in kept]
    return attach_cov({"rows": rows, "se_type": "cluster", "dropped": dropped,
                       "fit": {"r2": float(result.rsquared_within), "groups": int(groups), "rmse": float(np.sqrt(np.mean(resid**2)))},
                       "plot": {"actual": thin(fitted + resid), "fitted": thin(fitted), "resid": thin(resid)}}, rows, result.cov.loc[used, used].to_numpy())


def fit_iv(ctx: Context, kind: str = "2sls") -> dict:
    endogenous = [j for j, p in enumerate(ctx.predictors) if p["meta"]["source"] in ctx.spec.endog]
    exogenous = [j for j in range(len(ctx.predictors)) if j not in endogenous]
    if not endogenous:
        return {"error": message("err.needEndogenous")}
    if ctx.instruments is None or ctx.instruments.shape[1] < len(endogenous):
        return {"error": message("err.fewInstruments")}

    names = [p["name"] for p in ctx.predictors]
    exog = pd.DataFrame(np.column_stack([np.ones(ctx.n), ctx.X[:, exogenous]]), columns=["const", *[names[j] for j in exogenous]])
    endog = pd.DataFrame(ctx.X[:, endogenous], columns=[names[j] for j in endogenous])
    instruments = pd.DataFrame(ctx.instruments, columns=[f"z_{i}" for i in range(ctx.instruments.shape[1])])
    dependent = pd.Series(ctx.y, name="y")
    base = IV2SLS(dependent, exog, endog, instruments).fit(cov_type="robust" if ctx.spec.robust else "unadjusted")
    if kind == "liml":
        result = IVLIML(dependent, exog, endog, instruments).fit(cov_type="robust" if ctx.spec.robust else "unadjusted")
    elif kind == "gmm":
        result = IVGMM(dependent, exog, endog, instruments).fit(cov_type="robust")
    else:
        result = base

    first_stage_f = float(np.min(base.first_stage.diagnostics["f.stat"]))
    if first_stage_f < 10:
        ctx.warnings.append(message("warn.ivWeak", f=f"{first_stage_f:.1f}"))
    sargan = None
    if ctx.instruments.shape[1] > len(endogenous):
        test = result.j_stat if kind == "gmm" else base.sargan
        if np.isfinite(getattr(test, "pval", np.nan)):
            sargan = {"stat": float(test.stat), "p": float(test.pval), "df": int(test.df)}
            if sargan["p"] < 0.05:
                ctx.warnings.append(message("warn.ivSargan"))
    ctx.warnings.append(message("warn.ivEndogenous", names=", ".join(names[j] for j in endogenous)))

    order = ["const", *[names[j] for j in exogenous], *[names[j] for j in endogenous]]
    ctx.predictors = [ctx.predictors[j] for j in [*exogenous, *endogenous]]
    ctx.X = ctx.X[:, [*exogenous, *endogenous]]
    ci = result.conf_int()
    rows = rows_from_arrays(ctx, result.params[order], result.std_errors[order], result.tstats[order], result.pvalues[order],
                            ci.loc[order].to_numpy(), sd_y=float(np.std(ctx.y, ddof=1)))
    fitted = np.asarray(result.fitted_values).ravel()
    resid = np.asarray(result.resids).ravel()
    return attach_cov({"rows": rows, "se_type": "robust" if ctx.spec.robust else "classic", "robust": ctx.spec.robust,
                       "fit": {"r2": float(result.rsquared), "rmse": float(np.sqrt(np.mean(resid**2))), "firstStageF": first_stage_f, "sargan": sargan},
                       "plot": {"actual": thin(ctx.y), "fitted": thin(fitted), "resid": thin(resid)}}, rows, result.cov.loc[order, order].to_numpy())
