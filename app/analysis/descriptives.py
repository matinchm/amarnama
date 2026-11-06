"""Descriptive statistics ("Table 1") and single-variable profiles."""

import numpy as np

from app.datasets.typing import ColumnInfo, TypedDataset


def numeric_summary(values: np.ndarray) -> dict | None:
    v = values[~np.isnan(values)]
    if not len(v):
        return None
    sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    mean = float(v.mean())
    skew = float(((v - mean) ** 3).mean() / sd**3) if sd > 0 and len(v) > 2 else 0.0
    q1, median, q3 = np.percentile(v, [25, 50, 75])
    return {"n": int(len(v)), "mean": mean, "sd": sd, "min": float(v.min()), "q1": float(q1),
            "median": float(median), "q3": float(q3), "max": float(v.max()), "skew": skew}


def descriptive_rows(ds: TypedDataset) -> list[dict]:
    """One row per usable variable. Binary variables report the share of the positive level as the mean."""
    rows = []
    for col in ds.usable_columns():
        if col.type == "categorical":
            n = col.n - col.n_missing
            top = max(col.levels, key=lambda level: col.counts.get(level, 0))
            rows.append({"column": col.name, "type": col.type, "categorical": True, "n": n,
                         "levels": len(col.levels), "top": top, "top_share": col.counts.get(top, 0) / n if n else 0})
        else:
            summary = numeric_summary(ds.numeric[col.name])
            if summary:
                rows.append({"column": col.name, "type": col.type, "categorical": False,
                             "binary": col.type == "binary", "positive": col.levels[1] if col.type == "binary" else None, **summary})
    return rows


def profile(ds: TypedDataset, col: ColumnInfo) -> dict:
    """Sidebar profile of one variable: statistics plus what its chart needs."""
    if col.type in ("numeric", "ordinal"):
        return {"kind": "numeric", "summary": numeric_summary(ds.numeric[col.name]), "values": ds.numeric[col.name]}
    if col.levels:
        n = col.n - col.n_missing
        items = sorted(({"label": level, "value": col.counts.get(level, 0), "share": col.counts.get(level, 0) / n if n else 0}
                        for level in col.levels), key=lambda item: -item["value"])
        return {"kind": "categorical", "items": items}
    return {"kind": "none"}
