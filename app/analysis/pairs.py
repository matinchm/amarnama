"""Two-variable analysis; the test follows from the variable types:
    numeric × numeric         → Pearson (and Spearman) correlation
    categorical × numeric     → Welch t-test (2 groups) or one-way ANOVA (3+ groups)
    categorical × categorical → chi-square test of independence with Cramér's V
Results are plain dicts (JSON-safe) so they can be cached and rendered by templates."""

import numpy as np
import pandas as pd
from scipy import stats

from app.datasets.typing import ColumnInfo, TypedDataset

MAX_SCATTER_POINTS = 1200


def strength_key(value: float) -> str:
    if value < 0.1:
        return "strength.negligible"
    if value < 0.3:
        return "strength.weak"
    if value < 0.5:
        return "strength.moderate"
    if value < 0.7:
        return "strength.strong"
    return "strength.veryStrong"


def _none(reason: str) -> dict:
    return {"kind": "none", "reason": reason}


def _thin(values: np.ndarray, limit: int = MAX_SCATTER_POINTS) -> list[float]:
    step = max(1, int(np.ceil(len(values) / limit)))
    return values[::step].round(6).tolist()


def _ranks(ds: TypedDataset, name: str) -> np.ndarray:
    key = ("rank", name)
    if key not in ds.memo:
        ds.memo[key] = stats.rankdata(ds.numeric[name])
    return ds.memo[key]


def correlation(ds: TypedDataset, a: ColumnInfo, b: ColumnInfo) -> dict:
    x, y = ds.numeric[a.name], ds.numeric[b.name]
    mask = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[mask], y[mask]
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return _none("pair.noCorrData")
    r, p = stats.pearsonr(x, y)
    if mask.all():               # Spearman = Pearson on ranks; with no gaps each column is ranked once, not once per pair
        rho = np.corrcoef(_ranks(ds, a.name), _ranks(ds, b.name))[0, 1]
    else:
        rho = stats.spearmanr(x, y).statistic
    slope, intercept = np.polyfit(x, y, 1)
    return {
        "kind": "corr", "a": a.name, "b": b.name, "n": int(len(x)), "r": float(r), "p": float(p), "rho": float(rho),
        "slope": float(slope), "intercept": float(intercept), "strength": abs(float(r)),
        "xs": _thin(x), "ys": _thin(y),
    }


def _box_summary(values: np.ndarray) -> dict:
    """What a box plot needs, so raw values never leave the server."""
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    outliers = values[(values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)]
    return {
        "q1": float(q1), "median": float(median), "q3": float(q3),
        "low": float(inside.min()), "high": float(inside.max()),
        "min": float(values.min()), "max": float(values.max()), "outliers": outliers[:30].round(6).tolist(),
    }


def group_comparison(ds: TypedDataset, a: ColumnInfo, b: ColumnInfo) -> dict:
    category, numeric = (a, b) if a.is_categorical else (b, a)
    labels, values = ds.categories[category.name], ds.numeric[numeric.name]
    groups = []
    for level in category.levels:
        v = values[(labels == level) & ~np.isnan(values)]
        if len(v) >= 2:
            groups.append({"level": level, "n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                           "se": float(v.std(ddof=1) / np.sqrt(len(v))), "box": _box_summary(v), "_v": v})
    if len(groups) < 2:
        return _none("pair.noGroupData")

    all_values = np.concatenate([g["_v"] for g in groups])
    grand = all_values.mean()
    between = sum(g["n"] * (g["mean"] - grand) ** 2 for g in groups)
    within = sum(((g["_v"] - g["mean"]) ** 2).sum() for g in groups)
    eta2 = float(between / (between + within)) if between + within > 0 else 0.0
    result = {"kind": "group", "cat": category.name, "num": numeric.name, "N": int(len(all_values)),
              "eta2": eta2, "strength": float(np.sqrt(eta2))}

    if len(groups) == 2:
        g1, g2 = groups
        test = stats.ttest_ind(g1["_v"], g2["_v"], equal_var=False)
        ci = test.confidence_interval(0.95)
        pooled = np.sqrt(((g1["n"] - 1) * g1["sd"] ** 2 + (g2["n"] - 1) * g2["sd"] ** 2) / (g1["n"] + g2["n"] - 2))
        result.update(test="t", stat=float(test.statistic), df1=float(test.df), p=float(test.pvalue),
                      diff=g1["mean"] - g2["mean"], diff_lo=float(ci.low), diff_hi=float(ci.high),
                      d=float((g1["mean"] - g2["mean"]) / pooled) if pooled > 0 else 0.0)
    else:
        test = stats.f_oneway(*[g["_v"] for g in groups])
        result.update(test="anova", stat=float(test.statistic), df1=len(groups) - 1, df2=int(len(all_values) - len(groups)), p=float(test.pvalue))
    for g in groups:
        t_crit = stats.t.ppf(0.975, g["n"] - 1)
        g["lo"], g["hi"] = g["mean"] - t_crit * g["se"], g["mean"] + t_crit * g["se"]
        del g["_v"]
    result["groups"] = groups
    return result


def chi_square(ds: TypedDataset, a: ColumnInfo, b: ColumnInfo) -> dict:
    ia = pd.Categorical(ds.categories[a.name], categories=a.levels).codes      # -1 = missing
    ib = pd.Categorical(ds.categories[b.name], categories=b.levels).codes
    mask = (ia >= 0) & (ib >= 0)
    cells = np.bincount(ia[mask].astype(np.int64) * len(b.levels) + ib[mask], minlength=len(a.levels) * len(b.levels))
    table = cells.reshape(len(a.levels), len(b.levels))
    rows = [i for i in range(len(a.levels)) if table[i].sum() > 0]
    cols = [j for j in range(len(b.levels)) if table[:, j].sum() > 0]
    table = table[np.ix_(rows, cols)] if rows and cols else table
    total = int(table.sum())
    if total < 10 or len(rows) < 2 or len(cols) < 2:
        return _none("pair.noTableData")
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    v = float(np.sqrt(chi2 / (total * min(len(rows) - 1, len(cols) - 1))))
    return {
        "kind": "chi", "a": a.name, "b": b.name, "N": total, "chi": float(chi2), "df": int(dof), "p": float(p), "V": v, "strength": v,
        "row_levels": [a.levels[i] for i in rows], "col_levels": [b.levels[j] for j in cols], "observed": table.tolist(),
        "small_fraction": float((expected < 5).mean()),
    }


def analyze_pair(ds: TypedDataset, a: ColumnInfo, b: ColumnInfo) -> dict:
    """Relationship between two usable columns; memoized for this dataset version."""
    key = ("pair", a.name, b.name)
    if key not in ds.memo:
        if a.is_numeric and b.is_numeric:
            ds.memo[key] = correlation(ds, a, b)
        elif a.is_categorical and b.is_categorical:
            ds.memo[key] = chi_square(ds, a, b)
        else:
            ds.memo[key] = group_comparison(ds, a, b)
    return ds.memo[key]


def is_informative(result: dict) -> bool:
    """Significant, non-trivial, and not an almost-duplicate or derived column (x and x²)."""
    return result["kind"] != "none" and result["p"] < 0.05 and 0.1 < result["strength"] < 0.95
