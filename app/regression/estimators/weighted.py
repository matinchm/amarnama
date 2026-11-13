"""Probability (survey) weights for logit, probit and Poisson: weighted maximum likelihood with a weighted sandwich covariance.

Newton-Raphson on the weighted log-likelihood (observed information). Covariance  V = n/(n-1) · A⁻¹ B A⁻¹  with
A = Σ wᵢ (−∂²ℓᵢ/∂β∂β′) and B = Σ wᵢ² sᵢ sᵢ′, sᵢ the unweighted score of observation i; the factor n/(n-1) is Stata's `vce(robust)`
convention for probability weights. Stratification and clustering of the sampling design are not modelled (use clustering for PSUs)."""

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

from app.regression.diagnostics import message
from app.regression.estimators.common import Context, attach_cov, information, rows_from_arrays, scaled_design

Z95 = stats.norm.ppf(0.975)


def _logit(eta, y):
    p = 1 / (1 + np.exp(-eta))
    return p, y - p, p * (1 - p)                       # mean, score weight (dℓ/dη), information weight (−d²ℓ/dη²)


def _probit(eta, y):
    p = np.clip(stats.norm.cdf(eta), 1e-12, 1 - 1e-12)
    lam = stats.norm.pdf(eta)
    score = np.where(y == 1, lam / p, -lam / (1 - p))
    info = np.where(y == 1, eta * lam / p + (lam / p) ** 2, -eta * lam / (1 - p) + (lam / (1 - p)) ** 2)
    return p, score, info


def _poisson(eta, y):
    mu = np.exp(np.clip(eta, -30, 30))
    return mu, y - mu, mu


FAMILIES = {"logit": _logit, "probit": _probit, "poisson": _poisson}


def fit_weighted(ctx: Context, family: str) -> dict:
    w = ctx.weights
    y = ctx.y
    X, scale = scaled_design(ctx.X)
    n, k = X.shape
    binary = family in ("logit", "probit")
    events = float(np.sum(w * y)) if binary else 0.0
    if binary and (np.sum(y) < 5 or n - np.sum(y) < 5):
        return {"error": message("err.rareOutcome")}
    link = FAMILIES[family]
    beta = np.zeros(k)
    if family == "poisson":
        beta[0] = np.log(max(np.average(y, weights=w), 1e-3))
    converged = False
    for _ in range(200):
        eta = X @ beta
        _, score, info = link(eta, y)
        gradient = X.T @ (w * score)
        hessian = (X * (w * info)[:, None]).T @ X
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return {"error": message("err.singular")}
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            converged = True
            break
    if not converged:
        ctx.warnings.append(message("warn.noConverge"))
    eta = X @ beta
    mu, score, info = link(eta, y)
    bread = np.linalg.inv((X * (w * info)[:, None]).T @ X)
    meat = (X * (w**2 * score**2)[:, None]).T @ X
    cov_scaled = n / (n - 1) * bread @ meat @ bread
    params, cov = beta / scale, cov_scaled / np.outer(scale, scale)
    bse = np.sqrt(np.diag(cov))
    z = params / bse
    ci = np.column_stack([params - Z95 * bse, params + Z95 * bse])
    rows = rows_from_arrays(ctx, params, bse, z, 2 * stats.norm.sf(np.abs(z)), ci)
    for row in rows:
        if row["meta"] and family != "probit":
            row.update(ratio=float(np.exp(row["b"])), ratioLo=float(np.exp(row["lo"])), ratioHi=float(np.exp(row["hi"])))
    # weighted log-likelihood, null log-likelihood and the Wald test of all slopes (the LR test is not valid under probability weights)
    if family == "logit":
        ll = float(np.sum(w * (y * np.log(np.clip(mu, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - mu, 1e-12, 1)))))
        p0 = np.average(y, weights=w)
        llnull = float(np.sum(w * (y * np.log(p0) + (1 - y) * np.log(1 - p0))))
    elif family == "probit":
        ll = float(np.sum(w * (y * np.log(mu) + (1 - y) * np.log(1 - mu))))
        p0 = np.average(y, weights=w)
        llnull = float(np.sum(w * (y * np.log(p0) + (1 - y) * np.log(1 - p0))))
    else:
        from scipy.special import gammaln

        ll = float(np.sum(w * (y * np.log(np.maximum(mu, 1e-12)) - mu - gammaln(y + 1))))
        m0 = np.average(y, weights=w)
        llnull = float(np.sum(w * (y * np.log(max(m0, 1e-12)) - m0 - gammaln(y + 1))))
    slopes = slice(1, None)
    wald = float(beta[slopes] @ np.linalg.solve(cov_scaled[slopes, slopes], beta[slopes])) if k > 1 else 0.0
    fit = {"lr": wald, "df1": k - 1, "pLR": float(stats.chi2.sf(wald, max(k - 1, 1))), "pseudo": 1 - ll / llnull if llnull else 0.0,
           **information(ll, k, n), "weighted": True}
    out = {"rows": rows, "se_type": "robust", "robust": True, "ratio_label": "OR" if family == "logit" else None if binary else "IRR", "fit": fit}
    if binary:
        probs = mu
        fpr, tpr, _ = roc_curve(y, probs, sample_weight=w)
        step = max(1, len(fpr) // 150)
        base = max(events, float(np.sum(w)) - events) / float(np.sum(w))
        fit.update(acc=float(np.average((probs >= 0.5) == y, weights=w)), base=base, auc=float(roc_auc_score(y, probs, sample_weight=w)),
                   events=int(np.sum(y)), nonEvents=int(n - np.sum(y)))
        out["roc"] = [[float(a), float(b)] for a, b in zip(fpr[::step], tpr[::step], strict=True)] + [[1.0, 1.0]]
        average_slope = {"logit": np.average(mu * (1 - mu), weights=w), "probit": np.average(stats.norm.pdf(eta), weights=w)}[family]
        for row in (r for r in rows if r["meta"]):
            row["effect"] = float(row["b"] * average_slope)
    else:
        fit["dispersion"] = float(np.sum(w * (y - mu) ** 2 / np.maximum(mu, 1e-12)) / np.sum(w))
        for row in (r for r in rows if r["meta"]):
            row["effect"] = float(row["b"] * np.average(mu, weights=w))
    attach_cov(out, rows, cov)
    return out
