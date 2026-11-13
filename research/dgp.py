"""Data-generating processes for the Monte Carlo study.

Each DGP is `make(n, seed, **params) -> (frame, truth)`. `truth` describes the problem for the strategies:
  y, x          outcome and predictor names;  target, beta   the parameter of interest and its true value;
  entity, time  panel / time columns (or None);  endog, inst  endogenous regressors and instruments (or []);
  baseline      the estimator a user would use without any diagnostics ("ols" or "poisson");
  oracle        (method, robust) the estimator that is correct for this DGP;  family  a label for reporting."""

import numpy as np
import pandas as pd

BETA = 1.0


def _truth(**kw) -> dict:
    base = {"y": "y", "x": ["x1", "x2"], "target": "x1", "beta": BETA, "entity": None, "time": None, "endog": [], "inst": [],
            "baseline": "ols", "oracle": ("ols", True), "family": "linear"}
    return base | kw


def homoskedastic(n: int, seed: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 1 + BETA * x1 + 0.5 * x2 + rng.normal(size=n)}), _truth(oracle=("ols", False))


def heteroskedastic(n: int, seed: int, delta: float) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    sd = np.exp(0.5 * delta * x1)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 1 + BETA * x1 + 0.5 * x2 + rng.normal(size=n) * sd}), _truth(oracle=("wls", False))


def ar1_errors(n: int, seed: int, rho: float) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    x1 = np.zeros(n)
    for t in range(1, n):                                           # persistent regressor: the case where autocorrelation hurts
        x1[t] = 0.7 * x1[t - 1] + rng.normal()
    x2 = rng.normal(size=n)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.normal()
    frame = pd.DataFrame({"year": np.arange(1300, 1300 + n), "x1": x1, "x2": x2, "y": 1 + BETA * x1 + 0.5 * x2 + e})
    return frame, _truth(time="year", oracle=("glsar", False), family="time series")


def contaminated(n: int, seed: int, eps: float) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    scale = np.where(rng.random(n) < eps, 5.0, 1.0)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 1 + BETA * x1 + 0.5 * x2 + rng.normal(size=n) * scale}), _truth(oracle=("rlm", False))


def collinear(n: int, seed: int, corr: float) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = corr * x1 + np.sqrt(1 - corr**2) * rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 1 + BETA * x1 + 0.5 * x2 + rng.normal(size=n)}), _truth(oracle=("ols", False))


def instrumental(n: int, seed: int, strength: float) -> tuple[pd.DataFrame, dict]:
    """Endogenous regressor `endog` (true effect 1) with one instrument whose expected first-stage F is about `strength`."""
    rng = np.random.default_rng(seed)
    z, w = rng.normal(size=n), rng.normal(size=n)
    shared = rng.normal(size=n)
    pi = np.sqrt(strength / n)
    endog = pi * z + shared + rng.normal(size=n) * 0.5
    y = 1 + BETA * endog + 0.5 * w + 1.0 * shared + rng.normal(size=n)
    frame = pd.DataFrame({"endog": endog, "w": w, "z": z, "y": y})
    return frame, _truth(x=["endog", "w"], target="endog", endog=["endog"], inst=["z"], oracle=("iv", False), family="instrumental variables")


def counts(n: int, seed: int, kind: str, param: float) -> tuple[pd.DataFrame, dict]:
    """True log-rate coefficient 0.3. kind: poisson | nb (param = alpha, Var = mu + alpha mu^2) | zip (param = zero-inflation share)."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    mu = np.exp(0.5 + 0.3 * x1 - 0.2 * x2)
    if kind == "poisson":
        y = rng.poisson(mu)
        oracle = ("poisson", False)
    elif kind == "nb":
        y = rng.negative_binomial(1 / param, 1 / (1 + param * mu))
        oracle = ("negbin", False)
    else:
        y = np.where(rng.random(n) < param, 0, rng.poisson(mu))
        oracle = ("zip", False)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y}), _truth(beta=0.3, baseline="poisson", oracle=oracle, family="counts")


def panel(n: int, seed: int, fe_consistent: bool, periods: int) -> tuple[pd.DataFrame, dict]:
    """`n` is the total number of rows; units = n // periods. fe_consistent: the unit effect is correlated with x1 (only FE is
    consistent); otherwise it is independent of x1 (RE is consistent and efficient)."""
    rng = np.random.default_rng(seed)
    units = max(8, n // periods)
    effect = rng.normal(size=units)
    rows = []
    for u in range(units):
        for t in range(periods):
            x1 = rng.normal() + (0.8 * effect[u] if fe_consistent else 0.0)
            x2 = rng.normal()
            rows.append((f"u{u}", 1390 + t, x1, x2, 1 + BETA * x1 + 0.5 * x2 + effect[u] + rng.normal()))
    frame = pd.DataFrame(rows, columns=["unit", "year", "x1", "x2", "y"])
    return frame, _truth(entity="unit", time="year", oracle=("fe" if fe_consistent else "re", False), family="panel")


SAMPLE_SIZES = (30, 100, 500, 2000)

# (dgp id, function, parameter grid). The grid is the DECISION list of the research plan.
CELLS = [
    ("homoskedastic", homoskedastic, [{}]),
    ("heteroskedastic", heteroskedastic, [{"delta": d} for d in (0.3, 0.6, 1.0)]),
    ("ar1", ar1_errors, [{"rho": r} for r in (0.3, 0.6, 0.9)]),
    ("contaminated", contaminated, [{"eps": e} for e in (0.05, 0.10)]),
    ("collinear", collinear, [{"corr": c} for c in (0.9, 0.99)]),
    ("iv", instrumental, [{"strength": f} for f in (5, 20, 100)]),
    ("counts", counts, [{"kind": "poisson", "param": 0.0}, {"kind": "nb", "param": 0.5}, {"kind": "nb", "param": 1.5},
                         {"kind": "zip", "param": 0.2}, {"kind": "zip", "param": 0.4}]),
    ("panel", panel, [{"fe_consistent": f, "periods": t} for f in (True, False) for t in (5, 20)]),
]
