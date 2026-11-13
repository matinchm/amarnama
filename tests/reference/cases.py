"""Validation cases: Amarnama's estimates against references that are independent of statsmodels/linearmodels.

Two kinds of reference:
  * published certified values: NIST Statistical Reference Datasets (Longley; Wampler 1 and 2 generated from their formulas);
  * independent implementations written here with plain numpy/scipy (closed-form OLS with HC1 and cluster sandwiches, the
    within estimator, 2SLS, Newton-Raphson logit/probit, IRLS Poisson, median regression by linear programming, Tobit by
    direct maximisation).
Every case returns rows (case, quantity, reference, amarnama, lre) where lre = -log10(|a - r| / |r|), the number of
matching significant digits (NIST's measure)."""

import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from app.datasets.typing import type_dataset
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec

# NIST StRD, Longley, certified values (https://www.itl.nist.gov/div898/strd/lls/data/Longley.shtml)
LONGLEY_CERTIFIED = {
    "_cons": (-3482258.63459582, 890420.383607373),
    "GNPDEFL": (15.0618722713733, 84.9149257747669),
    "GNP": (-0.358191792925910e-01, 0.334910077722432e-01),
    "UNEMP": (-0.202022980381683e-01, 0.488399681651699e-02),
    "ARMED": (-0.103322686717359e-01, 0.214274163161675e-02),
    "POP": (-0.511041056535807e-01, 0.226073200069370),
    "YEAR": (1829.15146461355, 455.478499142212),
}
LONGLEY_R2 = 0.995479004577296


def lre(value: float, reference: float) -> float:
    if reference == 0:
        return 15.0 if abs(value) < 1e-12 else -math.log10(abs(value))
    error = abs(value - reference) / abs(reference)
    return 15.0 if error < 1e-15 else -math.log10(error)


def _typed(frame: pd.DataFrame, numeric: tuple[str, ...] = ()):
    """Typed dataset; `numeric` columns are forced to numeric, like a user correcting an equally spaced regressor typed as an ID."""
    return type_dataset(frame, dataset_id="ref", version=1, name="ref", is_sample=False, overrides={"types": {c: "numeric" for c in numeric}})


def _rows(case: str, model: dict, reference: dict[str, tuple[float, float | None]]) -> list[tuple]:
    out = []
    for row in model["rows"]:
        name = row["name"] if row["meta"] else "_cons"
        if name not in reference:
            continue
        b, se = reference[name]
        out.append((case, f"{name}: coefficient", b, row["b"], lre(row["b"], b)))
        if se is not None:
            out.append((case, f"{name}: std. error", se, row["se"], lre(row["se"], se)))
    return out


def longley() -> list[tuple]:
    from statsmodels.datasets import longley as dataset

    raw = dataset.load_pandas().data
    frame = raw[["TOTEMP", "GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"]].astype(float)
    frame[["UNEMP", "ARMED"]] *= 100          # statsmodels' copy stores these two in units 100 times smaller than NIST's
    model = fit_model(_typed(frame), ModelSpec(y="TOTEMP", x=["GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"], method="ols"))
    rows = _rows("NIST Longley (OLS)", model, LONGLEY_CERTIFIED)
    rows.append(("NIST Longley (OLS)", "R²", LONGLEY_R2, model["fit"]["r2"], lre(model["fit"]["r2"], LONGLEY_R2)))
    return rows


def wampler(kind: int) -> list[tuple]:
    """Wampler 1: y = 1 + x + x² + x³ + x⁴ + x⁵ (all coefficients 1). Wampler 2: coefficients 1, 0.1, 0.01, 0.001, 1e-4, 1e-5."""
    x = np.arange(0.0, 21.0)
    truth = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] if kind == 1 else [1.0, 0.1, 0.01, 0.001, 1e-4, 1e-5]
    frame = pd.DataFrame({"x": x, "x2": x**2, "x3": x**3, "x4": x**4, "x5": x**5})
    frame["y"] = sum(b * x**i for i, b in enumerate(truth))
    model = fit_model(_typed(frame, ("x", "x2", "x3", "x4", "x5")), ModelSpec(y="y", x=["x", "x2", "x3", "x4", "x5"], method="ols"))
    reference = {"_cons": (truth[0], None), "x": (truth[1], None), "x2": (truth[2], None), "x3": (truth[3], None), "x4": (truth[4], None), "x5": (truth[5], None)}
    return _rows(f"NIST Wampler {kind} (degree-5 polynomial)", model, reference)


# ------------------------------------------------------------------ independent implementations

def _design(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(len(frame)), *[frame[n].to_numpy(float) for n in names]])


def ols_sandwiches(frame: pd.DataFrame, y: str, names: list[str], cluster: str | None = None) -> list[tuple]:
    X, yv = _design(frame, names), frame[y].to_numpy(float)
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ yv
    e = yv - X @ beta
    out = []
    for label, kwargs, meat in (
        ("OLS robust (HC1)", {"robust": True}, None),
        ("OLS cluster-robust (CR1)", {"cluster": cluster}, cluster),
    ):
        if meat:
            groups = pd.factorize(frame[cluster])[0]
            g = groups.max() + 1
            scores = np.zeros((g, k))
            np.add.at(scores, groups, X * e[:, None])
            correction = g / (g - 1) * (n - 1) / (n - k)
            cov = correction * xtx_inv @ (scores.T @ scores) @ xtx_inv
        else:
            cov = n / (n - k) * xtx_inv @ (X.T @ (X * (e**2)[:, None])) @ xtx_inv
        model = fit_model(_typed(frame), ModelSpec(y=y, x=names, method="ols", **kwargs))
        ref = {"_cons": (beta[0], math.sqrt(cov[0, 0]))} | {nm: (beta[j + 1], math.sqrt(cov[j + 1, j + 1])) for j, nm in enumerate(names)}
        out += _rows(label, model, ref)
    return out


def within_estimator(frame: pd.DataFrame, y: str, names: list[str], entity: str) -> list[tuple]:
    """Fixed effects by demeaning. Coefficients are exact; the cluster-robust standard error agrees to about 2.8 digits (linearmodels applies
    a small-sample convention that differs by 0.17 percent in this design from the plain cluster sandwich)."""
    g = pd.factorize(frame[entity])[0]
    cols = [frame[n].to_numpy(float) for n in names]
    yv = frame[y].to_numpy(float)

    def demean(v):
        return v - pd.Series(v).groupby(g).transform("mean").to_numpy()

    X = np.column_stack([demean(c) for c in cols])
    yd = demean(yv)
    beta = np.linalg.solve(X.T @ X, X.T @ yd)
    e = yd - X @ beta
    groups = g.max() + 1
    scores = np.zeros((groups, X.shape[1]))
    np.add.at(scores, g, X * e[:, None])
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ (scores.T @ scores) @ bread                        # cluster-robust sandwich without a small-sample factor
    model = fit_model(_typed(frame), ModelSpec(y=y, x=names, method="fe", entity=entity))
    coefficients = _rows("Within (fixed effects) estimator", model, {nm: (beta[j], None) for j, nm in enumerate(names)})
    errors = _rows("Within estimator: cluster-robust SE", model, {nm: (beta[j], math.sqrt(cov[j, j])) for j, nm in enumerate(names)})
    return coefficients + [r for r in errors if "std. error" in r[1]]


def two_stage_least_squares(frame: pd.DataFrame, y: str, endog: str, exog: list[str], inst: str) -> list[tuple]:
    n = len(frame)
    yv = frame[y].to_numpy(float)
    X = _design(frame, [*exog, endog])
    Z = _design(frame, [*exog, inst])
    pz = Z @ np.linalg.solve(Z.T @ Z, Z.T @ X)
    beta = np.linalg.solve(pz.T @ X, pz.T @ yv)
    e = yv - X @ beta
    sigma2 = e @ e / n                                                    # linearmodels 'unadjusted' divides by n
    cov = sigma2 * np.linalg.inv(pz.T @ X)
    model = fit_model(_typed(frame), ModelSpec(y=y, x=[*exog, endog], method="iv", endog=[endog], inst=[inst]))
    names = ["_cons", *exog, endog]
    ref = {nm: (beta[j], math.sqrt(cov[j, j])) for j, nm in enumerate(names)}
    return _rows("2SLS (closed form)", model, ref)


def logit_probit(frame: pd.DataFrame, y: str, names: list[str], link: str) -> list[tuple]:
    X, yv = _design(frame, names), frame[y].to_numpy(float)
    cdf = (lambda z: 1 / (1 + np.exp(-z))) if link == "logit" else stats.norm.cdf
    pdf = (lambda z: cdf(z) * (1 - cdf(z))) if link == "logit" else stats.norm.pdf
    beta = np.zeros(X.shape[1])
    for _ in range(100):                                                   # Newton-Raphson on the log-likelihood
        z = X @ beta
        p = np.clip(cdf(z), 1e-12, 1 - 1e-12)
        w = pdf(z) / (p * (1 - p))
        score = X.T @ (w * (yv - p))
        if link == "logit":
            info = (X * (w * pdf(z))[:, None]).T @ X                      # canonical link: observed = expected information
        else:
            lam = stats.norm.pdf(z)
            curvature = np.where(yv == 1, z * lam / p + (lam / p) ** 2, -z * lam / (1 - p) + (lam / (1 - p)) ** 2)
            info = (X * curvature[:, None]).T @ X                         # observed information (negative Hessian)
        step = np.linalg.solve(info, score)
        beta += step
        if np.max(np.abs(step)) < 1e-12:
            break
    cov = np.linalg.inv(info)
    model = fit_model(_typed(frame), ModelSpec(y=y, x=names, method=link))
    ref = {nm: (beta[j], math.sqrt(cov[j, j])) for j, nm in enumerate(["_cons", *names])}
    return _rows(f"{link.capitalize()} (Newton-Raphson)", model, ref)


def poisson_irls(frame: pd.DataFrame, y: str, names: list[str]) -> list[tuple]:
    X, yv = _design(frame, names), frame[y].to_numpy(float)
    beta = np.zeros(X.shape[1])
    beta[0] = math.log(max(yv.mean(), 1e-3))
    for _ in range(200):
        mu = np.exp(X @ beta)
        step = np.linalg.solve((X * mu[:, None]).T @ X, X.T @ (yv - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-13:
            break
    cov = np.linalg.inv((X * np.exp(X @ beta)[:, None]).T @ X)
    model = fit_model(_typed(frame), ModelSpec(y=y, x=names, method="poisson"))
    ref = {nm: (beta[j], math.sqrt(cov[j, j])) for j, nm in enumerate(["_cons", *names])}
    return _rows("Poisson (IRLS)", model, ref)


def median_regression(frame: pd.DataFrame, y: str, names: list[str]) -> list[tuple]:
    """Median regression solved as a linear program (the defining optimisation problem; coefficients only)."""
    X, yv = _design(frame, names), frame[y].to_numpy(float)
    n, k = X.shape
    c = np.concatenate([np.zeros(k), 0.5 * np.ones(n), 0.5 * np.ones(n)])
    a_eq = np.hstack([X, np.eye(n), -np.eye(n)])
    result = optimize.linprog(c, A_eq=a_eq, b_eq=yv, bounds=[(None, None)] * k + [(0, None)] * (2 * n), method="highs")
    beta = result.x[:k]
    model = fit_model(_typed(frame), ModelSpec(y=y, x=names, method="quantile", tau=0.5))
    ref = {nm: (beta[j], None) for j, nm in enumerate(["_cons", *names])}
    return _rows("Median regression (linear program)", model, ref)


def tobit_direct(frame: pd.DataFrame, y: str, names: list[str]) -> list[tuple]:
    X, yv = _design(frame, names), frame[y].to_numpy(float)
    left = yv.min()
    censored = yv <= left

    def nll(params):
        beta, sigma = params[:-1], math.exp(params[-1])
        xb = X @ beta
        return -(np.where(censored, stats.norm.logcdf((left - xb) / sigma), stats.norm.logpdf((yv - xb) / sigma) - math.log(sigma))).sum()

    start = np.linalg.lstsq(X, yv, rcond=None)[0]
    solution = optimize.minimize(nll, np.append(start, 0.0), method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
    solution = optimize.minimize(nll, solution.x, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 20000})
    model = fit_model(_typed(frame), ModelSpec(y=y, x=names, method="tobit"))
    ref = {nm: (solution.x[j], None) for j, nm in enumerate(["_cons", *names])}
    return _rows("Tobit (direct maximisation)", model, ref)


def weighted_least_squares(frame: pd.DataFrame, y: str, names: list[str], weight: str) -> list[tuple]:
    """Probability-weighted OLS: beta = (X'WX)^-1 X'Wy and the weighted HC1 sandwich n/(n-k) (X'WX)^-1 [sum w^2 e^2 x x'] (X'WX)^-1."""
    X, yv, w = _design(frame, names), frame[y].to_numpy(float), frame[weight].to_numpy(float)
    n, k = X.shape
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = bread @ X.T @ (w * yv)
    e = yv - X @ beta
    cov = n / (n - k) * bread @ (X.T @ (X * (w**2 * e**2)[:, None])) @ bread
    model = fit_model(_typed(frame, (weight,)), ModelSpec(y=y, x=names, method="ols", weight=weight))
    ref = {nm: (beta[j], math.sqrt(cov[j, j])) for j, nm in enumerate(["_cons", *names])}
    return _rows("Weighted OLS (pweight sandwich)", model, ref)


def weighted_logit(frame: pd.DataFrame, y: str, names: list[str], weight: str) -> list[tuple]:
    """Weighted logit by Newton-Raphson; covariance n/(n-1) A^-1 B A^-1 with A the weighted information and B = sum w^2 s s'."""
    X, yv, w = _design(frame, names), frame[y].to_numpy(float), frame[weight].to_numpy(float)
    w = w / w.mean()
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ beta))
        step = np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X, X.T @ (w * (yv - p)))
        beta += step
        if np.max(np.abs(step)) < 1e-12:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    bread = np.linalg.inv((X * (w * p * (1 - p))[:, None]).T @ X)
    scores = (yv - p)[:, None] * X * w[:, None]
    cov = len(yv) / (len(yv) - 1) * bread @ (scores.T @ scores) @ bread
    model = fit_model(_typed(frame, (weight,)), ModelSpec(y=y, x=names, method="logit", weight=weight))
    ref = {nm: (beta[j], math.sqrt(cov[j, j])) for j, nm in enumerate(["_cons", *names])}
    return _rows("Weighted logit (pweight sandwich)", model, ref)


def simulated_frames() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(2024)
    n = 600
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    unit = rng.integers(0, 40, n)
    effect = rng.normal(size=40)[unit]
    z = rng.normal(size=n)
    shared = rng.normal(size=n)
    endog = 0.8 * z + shared + rng.normal(size=n) * 0.5
    y = 1 + 2 * x1 - x2 + effect + 0.7 * shared + rng.normal(size=n) * (1 + 0.5 * np.abs(x1))
    latent = 0.5 + x1 - 0.5 * x2 + rng.normal(size=n)
    base = pd.DataFrame({"x1": x1, "x2": x2, "unit": unit.astype(str), "y": y, "endog": endog, "z": z, "x3": rng.normal(size=n)})
    base["binary"] = (latent > 0).astype(int)
    base["count"] = rng.poisson(np.exp(0.3 + 0.4 * x1 - 0.2 * x2))
    base["censored"] = np.maximum(latent * 2, 0.0)
    base["w"] = rng.integers(1, 6, n).astype(float) + rng.random(n)
    return {"base": base}


def all_cases() -> list[tuple]:
    base = simulated_frames()["base"]
    rows: list[tuple] = []
    rows += longley() + wampler(1) + wampler(2)
    rows += ols_sandwiches(base, "y", ["x1", "x2"], cluster="unit")
    rows += within_estimator(base, "y", ["x1", "x2"], "unit")
    rows += two_stage_least_squares(base, "y", "endog", ["x1"], "z")
    rows += logit_probit(base, "binary", ["x1", "x2"], "logit") + logit_probit(base, "binary", ["x1", "x2"], "probit")
    rows += poisson_irls(base, "count", ["x1", "x2"])
    rows += median_regression(base, "y", ["x1", "x2"])
    rows += tobit_direct(base, "censored", ["x1", "x2"])
    rows += weighted_least_squares(base, "y", ["x1", "x2"], "w") + weighted_logit(base, "binary", ["x1", "x2"], "w")
    return rows
