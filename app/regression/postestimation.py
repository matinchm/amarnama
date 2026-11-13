"""After estimation: linear hypotheses on coefficients (Wald) and predictions with intervals.

Both work from what the result carries: coefficient rows, the covariance matrix `cov` with its axis names `cov_names`, and the fit
numbers. Models without a covariance matrix (penalized, multinomial, time-series) cannot be used here and say so."""

import math

import numpy as np
from scipy import stats

from app.regression.methods import T_METHODS


class PostError(Exception):
    def __init__(self, key: str, **params):
        super().__init__(key)
        self.key, self.params = key, params


def _vector(model: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    if not model.get("cov") or not model.get("cov_names"):
        raise PostError("post.noCov")
    names = model["cov_names"]
    by_name = {r["name"] if r["meta"] else "_cons": r["b"] for r in model["rows"] if not r.get("group")}
    b = np.array([by_name[n] for n in names], dtype=float)
    return names, b, np.array(model["cov"], dtype=float)


def coefficient_names(model: dict) -> list[str]:
    """Names usable in a hypothesis (the axes of the covariance matrix); empty when the model has none."""
    return list(model.get("cov_names") or [])


def wald(model: dict, selected: list[str], mode: str, constant: float = 0.0) -> dict:
    """Test a linear restriction on the coefficients.
    mode "zero":  every selected coefficient is 0           (q = number selected)
    mode "equal": b1 - b2 = constant                        (exactly two selected)
    mode "sum":   b1 + ... + bk = constant                  (one or more selected)
    F test (with the model's residual degrees of freedom) for t-based models, chi-square otherwise."""
    names, b, V = _vector(model)
    unknown = [s for s in selected if s not in names]
    if not selected or unknown:
        raise PostError("post.pickCoefficients")
    k = len(names)
    idx = [names.index(s) for s in selected]
    if mode == "zero":
        R = np.zeros((len(idx), k))
        for row, j in enumerate(idx):
            R[row, j] = 1.0
        r = np.zeros(len(idx))
        label = " = ".join(selected) + " = 0" if len(selected) == 1 else "; ".join(f"{s} = 0" for s in selected)
    elif mode == "equal":
        if len(idx) != 2:
            raise PostError("post.needTwo")
        R = np.zeros((1, k))
        R[0, idx[0]], R[0, idx[1]] = 1.0, -1.0
        r = np.array([constant])
        label = f"{selected[0]} − {selected[1]} = {constant:g}"
    elif mode == "sum":
        R = np.zeros((1, k))
        R[0, idx] = 1.0
        r = np.array([constant])
        label = " + ".join(selected) + f" = {constant:g}"
    else:
        raise PostError("post.pickCoefficients")
    diff = R @ b - r
    middle = R @ V @ R.T
    try:
        stat = float(diff @ np.linalg.solve(middle, diff))
    except np.linalg.LinAlgError:
        raise PostError("post.singular") from None
    q = R.shape[0]
    df2 = _residual_df(model)
    if model["method"] in T_METHODS and df2:
        f = stat / q
        out = {"test": "F", "stat": f, "df1": q, "df2": df2, "p": float(stats.f.sf(f, q, df2))}
    else:
        out = {"test": "χ²", "stat": stat, "df1": q, "df2": None, "p": float(stats.chi2.sf(stat, q))}
    estimate = float((R @ b)[0]) if q == 1 else None
    se = float(math.sqrt(middle[0, 0])) if q == 1 else None
    return {**out, "restriction": label, "estimate": estimate, "se": se, "q": q}


def _residual_df(model: dict) -> int | None:
    fit = model["fit"]
    if fit.get("df2"):
        return int(fit["df2"])
    if model["method"] in T_METHODS:
        cluster = model.get("cluster")
        if cluster:
            return int(cluster["count"]) - 1
        return max(int(model["n"]) - len(model["cov_names"] or []), 1)
    return None


INVERSE_LINKS = {
    "logit": lambda eta: 1 / (1 + np.exp(-eta)),
    "probit": stats.norm.cdf,
    "cloglog": lambda eta: 1 - np.exp(-np.exp(eta)),
}
LOG_LINK = ("poisson", "negbin", "genpoisson", "zip", "zinb", "gausslog", "gamma", "invgauss")


def design_vector(model: dict, values: dict[str, float | str], names: list[str]) -> np.ndarray:
    """x for the given values. `values` maps a source variable to a number (numeric variables) or to a level (categorical)."""
    by_name = {r["name"] if r["meta"] else "_cons": r for r in model["rows"] if not r.get("group")}
    x = np.zeros(len(names))
    for j, name in enumerate(names):
        if name == "_cons":
            x[j] = 1.0
            continue
        meta = by_name[name]["meta"]
        if meta["kind"] == "numeric":
            x[j] = float(values[meta["source"]])
        elif meta["kind"] == "dummy":
            x[j] = 1.0 if str(values[meta["source"]]) == str(meta["level"]) else 0.0
        elif name.endswith("²"):
            x[j] = float(values[meta["source"]]) ** 2
        elif " × " in name:
            a, b = name.split(" × ")
            x[j] = float(values[a]) * float(values[b])
        else:
            raise PostError("post.cannotPredict")
    return x


def predict(model: dict, values: dict[str, float | str], level: float = 0.95) -> dict:
    """Predicted value with a confidence interval for the mean and, for linear models, a prediction interval for a new observation.
    Linear models: identity link; binary models: probability; count and log-link models: expected value."""
    names, b, V = _vector(model)
    method, fit = model["method"], model["fit"]
    x = design_vector(model, values, names)
    eta = float(x @ b)
    se = float(math.sqrt(max(x @ V @ x, 0.0)))
    if method in INVERSE_LINKS:
        link, kind, interval_for_new = INVERSE_LINKS[method], "probability", None
    elif method in LOG_LINK:
        link, kind, interval_for_new = np.exp, "expected", None
    elif model["family"] == "linear" and method not in ("fraclogit", "beta"):
        link, kind = (np.exp if model.get("log") else (lambda e: e)), "mean"
        interval_for_new = True
    else:
        raise PostError("post.cannotPredict")
    df2 = _residual_df(model)
    crit = float(stats.t.ppf((1 + level) / 2, df2)) if method in T_METHODS and df2 else float(stats.norm.ppf((1 + level) / 2))
    out = {"kind": kind, "estimate": float(link(eta)), "lo": float(link(eta - crit * se)), "hi": float(link(eta + crit * se)),
           "linear_predictor": eta, "se_linear_predictor": se, "level": level, "log": bool(model.get("log"))}
    if interval_for_new and fit.get("rmse"):
        sd = math.sqrt(se**2 + float(fit["rmse"]) ** 2)
        out["new_lo"], out["new_hi"] = float(link(eta - crit * sd)), float(link(eta + crit * sd))
    return out
