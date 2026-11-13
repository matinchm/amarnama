"""Likelihood-based models: logit, probit, Poisson, negative binomial, ordered logit, multinomial logit."""

import warnings

import numpy as np
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools.sm_exceptions import ConvergenceWarning

try:                                          # removed in newer statsmodels, which only warns
    from statsmodels.tools.sm_exceptions import PerfectSeparationError
except ImportError:                           # pragma: no cover
    class PerfectSeparationError(Exception):  # type: ignore[no-redef]
        pass

from app.regression.diagnostics import MIN_ROWS_PER_PREDICTOR, VIF_LIMIT, joint_tests, message, vif
from app.regression.estimators.common import Context, attach_cov, coefficient_row, information, rows_from_arrays, scaled_design

Z95 = stats.norm.ppf(0.975)


def _attach_vif(rows: list[dict], X: np.ndarray, warns: list[dict]) -> None:
    values = vif(X)
    for row, v in zip((r for r in rows if r["meta"]), values, strict=False):
        row["vif"] = v
    if any(v > VIF_LIMIT for v in values):
        warns.append(message("warn.vif"))


def _fit(model, ctx: Context, **kwargs):
    """Fit while turning statsmodels' warnings into user-facing messages."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit(disp=0, **kwargs)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        ctx.warnings.append(message("warn.noConverge"))
    return result


def _likelihood_fit(result, parameters: int, n: int) -> dict:
    llf, llnull = float(result.llf), float(result.llnull)
    lr = 2 * (llf - llnull)
    df = int(result.df_model)
    return {"lr": lr, "df1": df, "pLR": float(stats.chi2.sf(lr, df)), "pseudo": 1 - llf / llnull, **information(llf, parameters, n)}


def fit_glm(ctx: Context, family: str) -> dict:
    """logit / probit / poisson / negbin."""
    X, scale = scaled_design(ctx.X)             # well-conditioned (a squared term can dwarf the intercept); mapped back below
    binary = family in ("logit", "probit")
    events = float(ctx.y.sum()) if binary else 0.0
    if binary and (events < 5 or ctx.n - events < 5):
        return {"error": message("err.rareOutcome")}
    model = {"logit": sm.Logit, "probit": sm.Probit, "poisson": sm.Poisson,
             "negbin": lambda y, x: sm.NegativeBinomial(y, x, loglike_method="nb2")}[family](ctx.y, X)
    cov = {"cov_type": "HC1"} if ctx.spec.robust else {}
    try:
        result = _fit(model, ctx, maxiter=300, **cov)
    except (PerfectSeparationError, np.linalg.LinAlgError):
        return {"error": message("warn.separation")}

    k = X.shape[1]
    params, bse = np.asarray(result.params)[:k] / scale, np.asarray(result.bse)[:k] / scale
    cov = np.asarray(result.cov_params())[:k, :k] / np.outer(scale, scale)
    z = params / bse
    pvalues = 2 * stats.norm.sf(np.abs(z))
    ci = np.column_stack([params - Z95 * bse, params + Z95 * bse])
    rows = rows_from_arrays(ctx, params, bse, z, pvalues, ci)
    for row in rows:
        if row["meta"] and family != "probit":
            row.update(ratio=float(np.exp(row["b"])), ratioLo=float(np.exp(row["lo"])), ratioHi=float(np.exp(row["hi"])))
    _attach_vif(rows, ctx.X, ctx.warnings)

    parameters = k + (1 if family == "negbin" else 0)
    fit = _likelihood_fit(result, parameters, ctx.n)
    output = {"rows": rows, "se_type": "robust" if ctx.spec.robust else "classic", "robust": ctx.spec.robust,
              "ratio_label": "OR" if family == "logit" else None if binary else "IRR", "fit": fit,
              "joint_tests": joint_tests(ctx.predictors, ctx.column_types, params, cov, 1, None)}
    attach_cov(output, rows, cov)

    mu = np.asarray(result.predict())
    if binary:
        if np.any(np.abs(params) > 1e3) or np.any((mu < 1e-7) | (mu > 1 - 1e-7)):
            ctx.warnings.append(message("warn.separation"))
        per_variable = MIN_ROWS_PER_PREDICTOR * (k - 1)
        if events < per_variable or ctx.n - events < per_variable:
            ctx.warnings.append(message("warn.fewEvents"))
        effects = np.asarray(result.get_margeff(at="overall", method="dydx").margeff) / scale[1:]     # per unit of the original variable
        for row, effect in zip((r for r in rows if r["meta"]), effects, strict=False):
            row["effect"] = float(effect)
        fpr, tpr, _ = roc_curve(ctx.y, mu)
        step = max(1, len(fpr) // 150)
        fit.update(acc=float(np.mean((mu >= 0.5) == ctx.y)), base=max(events, ctx.n - events) / ctx.n,
                   auc=float(roc_auc_score(ctx.y, mu)), events=int(events), nonEvents=int(ctx.n - events))
        output["roc"] = [[float(a), float(b)] for a, b in zip(fpr[::step], tpr[::step], strict=True)] + [[1.0, 1.0]]
    else:
        dispersion = float(np.sum((ctx.y - mu) ** 2 / np.maximum(mu, 1e-12)) / (ctx.n - k))
        fit["dispersion"] = dispersion
        for row in (r for r in rows if r["meta"]):                       # average marginal effect on the expected count: b * mean(mu)
            row["effect"] = float(row["b"] * np.mean(mu))
        if family == "poisson" and dispersion > 1.5:
            ctx.warnings.append(message("warn.overdispersion", ratio=f"{dispersion:.2f}"))
        if family == "negbin":
            alpha = float(np.asarray(result.params)[-1])
            fit["alpha"] = alpha
            if alpha < 2e-3:
                ctx.warnings.append(message("warn.alphaZero"))
    return output


def fit_ordered(ctx: Context, level_count: int, distr: str = "logit") -> dict:
    model = OrderedModel(ctx.y.astype(int), ctx.X, distr=distr)
    result = _fit(model, ctx, method="bfgs", maxiter=1000)
    p = ctx.X.shape[1]
    params, bse = np.asarray(result.params)[:p], np.asarray(result.bse)[:p]
    z = params / bse
    ci = np.column_stack([params - Z95 * bse, params + Z95 * bse])
    rows = rows_from_arrays(ctx, params, bse, z, 2 * stats.norm.sf(np.abs(z)), ci, constant=False)
    if distr == "logit":
        for row in rows:
            row.update(ratio=float(np.exp(row["b"])), ratioLo=float(np.exp(row["lo"])), ratioHi=float(np.exp(row["hi"])))
    _attach_vif(rows, ctx.X, ctx.warnings)
    ctx.warnings.append(message("warn.proportionalOdds"))

    counts = np.bincount(ctx.y.astype(int), minlength=level_count)
    null = float(sum(c * np.log(c / ctx.n) for c in counts if c))
    llf = float(result.llf)
    lr = 2 * (llf - null)
    probabilities = np.asarray(result.predict())
    accuracy = float(np.mean(probabilities.argmax(axis=1) == ctx.y.astype(int)))
    cutpoints = np.asarray(model.transform_threshold_params(result.params))[1:-1].tolist()
    return {"rows": rows, "se_type": "classic", "ratio_label": "OR" if distr == "logit" else None, "cutpoints": cutpoints,
            "fit": {"lr": lr, "df1": p, "pLR": float(stats.chi2.sf(lr, p)), "pseudo": 1 - llf / null,
                    "acc": accuracy, "base": float(counts.max() / ctx.n), **information(llf, p + level_count - 1, ctx.n)}}


def fit_multinomial(ctx: Context, levels: list[str]) -> dict:
    X, scale = scaled_design(ctx.X)
    result = _fit(sm.MNLogit(ctx.y.astype(int), X), ctx, maxiter=300)
    params, bse = np.asarray(result.params) / scale[:, None], np.asarray(result.bse) / scale[:, None]          # k × (J − 1)
    rows = []
    for j in range(params.shape[1]):
        group = levels[j + 1]
        b, se = params[:, j], bse[:, j]
        z = b / se
        p = 2 * stats.norm.sf(np.abs(z))
        rows.append(coefficient_row(name="_cons", meta=None, group=group, b=b[0], se=se[0], stat=z[0], p=p[0], lo=b[0] - Z95 * se[0], hi=b[0] + Z95 * se[0]))
        for a, predictor in enumerate(ctx.predictors, start=1):
            row = coefficient_row(name=predictor["name"], meta=predictor["meta"], group=group, b=b[a], se=se[a], stat=z[a], p=p[a],
                                  lo=b[a] - Z95 * se[a], hi=b[a] + Z95 * se[a], sd_x=float(np.std(ctx.X[:, a - 1], ddof=1)))
            row.update(ratio=float(np.exp(row["b"])), ratioLo=float(np.exp(row["lo"])), ratioHi=float(np.exp(row["hi"])))
            rows.append(row)
    probabilities = np.asarray(result.predict())
    counts = np.bincount(ctx.y.astype(int), minlength=len(levels))
    parameters = params.size
    fit = _likelihood_fit(result, parameters, ctx.n)
    fit.update(acc=float(np.mean(probabilities.argmax(axis=1) == ctx.y.astype(int))), base=float(counts.max() / ctx.n))
    return {"rows": rows, "se_type": "classic", "ratio_label": "RRR", "reference": levels[0], "levels": levels, "fit": fit}
