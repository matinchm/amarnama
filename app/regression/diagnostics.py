"""Model diagnostics: VIF, OLS assumption checks and joint Wald tests for categorical variables."""

import numpy as np
from scipy import stats

VIF_LIMIT = 10
MIN_ROWS_PER_PREDICTOR = 10
MIN_CLUSTERS = 30


def message(key: str, **params) -> dict:
    """User-facing message, translated when rendered (results stay language-neutral)."""
    return {"key": key, "params": params}


def vif(X: np.ndarray) -> list[float]:
    """VIF of each predictor column (X without intercept)."""
    if X.shape[1] < 2:
        return [1.0] * X.shape[1]
    # 1 / (1 − R²) of each predictor on the others (with intercept) is the diagonal of the inverse correlation matrix:
    # one p × p inversion instead of p regressions on all rows.
    with np.errstate(all="ignore"):
        corr = np.corrcoef(X, rowvar=False)
        try:
            values = np.diag(np.linalg.inv(corr))
        except np.linalg.LinAlgError:
            return [float("inf")] * X.shape[1]
    return [float(v) if np.isfinite(v) and v > 0 else float("inf") for v in values]


def ols_checks(*, n: int, k: int, max_vif: float, bp_p: float | None, resid: np.ndarray, rmse: float) -> list[dict]:
    """Classic assumption checks with pass/warn status (texts: check.<id>.<status>)."""
    checks = []
    per_variable = n / max(k - 1, 1)
    checks.append({"id": "size", "status": "pass" if per_variable >= MIN_ROWS_PER_PREDICTOR else "warn", "value": per_variable})
    checks.append({"id": "vif", "status": "pass" if max_vif <= VIF_LIMIT else "warn", "value": max_vif})
    if bp_p is not None:
        checks.append({"id": "hetero", "status": "pass" if bp_p >= 0.05 else "warn", "value": bp_p})
    jb_p = float(stats.jarque_bera(resid).pvalue)
    checks.append({"id": "normality", "status": "pass" if jb_p >= 0.05 else "warn", "value": jb_p})
    outliers = int(np.sum(np.abs(resid / rmse) > 3)) if rmse > 0 else 0
    checks.append({"id": "outliers", "status": "pass" if outliers == 0 else "warn", "value": outliers})
    return checks


def joint_tests(predictors: list[dict], ds_types: dict[str, str], params: np.ndarray, cov: np.ndarray,
                offset: int, df: int | None) -> list[dict]:
    """Wald test that all dummies of a categorical variable are zero ("does city matter at all?").
    `offset` is the index of the first predictor in `params` (1 with an intercept); df=None → χ² test."""
    by_source: dict[str, list[int]] = {}
    for j, p in enumerate(predictors):
        source = p["meta"]["source"]
        if p["meta"]["kind"] == "dummy" and ds_types.get(source) == "categorical":
            by_source.setdefault(source, []).append(j + offset)
    tests = []
    for source, idx in by_source.items():
        if len(idx) < 2:
            continue
        b = params[idx]
        try:
            wald = float(b @ np.linalg.solve(cov[np.ix_(idx, idx)], b))
        except np.linalg.LinAlgError:
            continue
        q = len(idx)
        if df:
            tests.append({"name": source, "q": q, "test": "F", "df2": df, "stat": wald / q, "p": float(stats.f.sf(wald / q, q, df))})
        else:
            tests.append({"name": source, "q": q, "test": "χ²", "stat": wald, "p": float(stats.chi2.sf(wald, q))})
    return tests
