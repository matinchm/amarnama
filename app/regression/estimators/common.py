"""What every estimator receives (Context) and how it reports coefficients (coefficient rows)."""

from dataclasses import dataclass, field

import numpy as np
import statsmodels.api as sm

from app.datasets.typing import ColumnInfo
from app.regression.spec import ModelSpec


@dataclass
class Context:
    spec: ModelSpec
    outcome: ColumnInfo
    y: np.ndarray                         # outcome on complete rows (logged / coded as the method needs)
    X: np.ndarray                         # predictors on complete rows, no intercept (n × p)
    predictors: list[dict]                # name + meta per column of X
    column_types: dict[str, str]          # type of every source column (for joint tests)
    warnings: list[dict] = field(default_factory=list)
    clusters: np.ndarray | None = None    # cluster index per row (OLS clustered errors)
    entities: np.ndarray | None = None    # panel unit per row (fixed effects)
    weights: np.ndarray | None = None     # sampling weights per row (probability weights)
    time_rank: np.ndarray | None = None   # period code per row (0 = earliest) when a time variable was given
    instruments: np.ndarray | None = None # IV: excluded instruments (n × q)
    instrument_names: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.y)


def _float(v) -> float:
    v = float(v)
    return v if np.isfinite(v) else float("nan")


def coefficient_row(*, name: str, meta: dict | None, b, se, stat, p, lo, hi, sd_x: float = 0.0, sd_y: float = 1.0, group: str | None = None) -> dict:
    """One coefficient. `sb/slo/shi` are the standardized effect (b·sd(x)/sd(y)) used to compare predictors."""
    row = {"name": name, "meta": meta, "group": group, "b": _float(b), "se": _float(se), "stat": _float(stat),
           "p": _float(p), "lo": _float(lo), "hi": _float(hi)}
    if meta:
        factor = sd_x / sd_y if sd_y else 0.0
        row.update(sb=row["b"] * factor, slo=row["lo"] * factor, shi=row["hi"] * factor)
    return row


def rows_from_arrays(ctx: Context, params, bse, stats, pvalues, ci, *, constant: bool = True, sd_y: float = 1.0,
                     constant_name: str = "_cons") -> list[dict]:
    """Coefficient rows for [intercept, predictors...] given aligned arrays (ci is n × 2)."""
    params, bse, stats, pvalues, ci = (np.asarray(a, dtype=float) for a in (params, bse, stats, pvalues, ci))
    rows = []
    offset = 1 if constant else 0
    if constant:
        rows.append(coefficient_row(name=constant_name, meta=None, b=params[0], se=bse[0], stat=stats[0], p=pvalues[0], lo=ci[0, 0], hi=ci[0, 1]))
    for j, predictor in enumerate(ctx.predictors):
        i = j + offset
        rows.append(coefficient_row(name=predictor["name"], meta=predictor["meta"], b=params[i], se=bse[i], stat=stats[i],
                                    p=pvalues[i], lo=ci[i, 0], hi=ci[i, 1], sd_x=float(np.std(ctx.X[:, j], ddof=1)), sd_y=sd_y))
    return rows


def scaled_design(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[1, X] with every predictor column divided by its root-mean-square, and those divisors (1 for the intercept).

    A squared term can be 15 orders of magnitude larger than the intercept column. Solvers that drop tiny singular
    values (statsmodels' pinv) then silently zero the intercept and bend the other coefficients. Fit on the scaled
    matrix, then map coefficients back with `params / scale`, standard errors with `bse / scale` and a covariance
    with `cov / outer(scale, scale)`; t, z, p, R² and the likelihood do not change."""
    scale = np.sqrt(np.mean(X**2, axis=0)) if len(X) else np.ones(X.shape[1])
    scale = np.where(scale == 0, 1.0, scale)
    return sm.add_constant(X / scale, has_constant="add"), np.concatenate([[1.0], scale])


def thin(values, limit: int = 1500) -> list[float]:
    """At most `limit` evenly spaced points, for diagnostic plots."""
    arr = np.asarray(values, dtype=float)
    step = max(1, int(np.ceil(len(arr) / limit)))
    return arr[::step].round(6).tolist()


def information(llf: float, parameters: int, n: int) -> dict:
    """Log-likelihood, AIC and BIC (parameters = estimated coefficients, the Stata convention)."""
    return {"logLik": float(llf), "aic": float(-2 * llf + 2 * parameters), "bic": float(-2 * llf + parameters * np.log(n))}


def attach_cov(output: dict, rows: list[dict], cov) -> dict:
    """Store the coefficient covariance matrix with the names of its axes (for Wald tests and predictions after estimation).
    Only kept when its size matches the coefficient rows; the engine turns it into JSON-safe lists."""
    cov = np.asarray(cov, dtype=float)
    if cov.ndim == 2 and cov.shape[0] == cov.shape[1] == len(rows):
        output["_cov"] = cov
        output["_cov_names"] = [r["name"] if r["meta"] else "_cons" for r in rows]
    return output
