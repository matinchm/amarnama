"""The overview analysis: data-quality notes, standout relationships and suggested models.
Computed once per dataset version (in the worker, behind the progress screen) and cached in Redis."""

import numpy as np

from app.analysis.descriptives import numeric_summary
from app.analysis.pairs import analyze_pair, is_informative
from app.core import cache
from app.datasets.typing import ColumnInfo, TypedDataset
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec

MAX_ANALYZED_COLUMNS = 30     # wide files stay fast: only the most complete columns are scanned
MAX_OUTCOMES = 10


def analysis_pool(ds: TypedDataset) -> list[ColumnInfo]:
    usable = ds.usable_columns()
    if len(usable) <= MAX_ANALYZED_COLUMNS:
        return usable
    keep = {c.name for c in sorted(usable, key=lambda c: c.n_missing)[:MAX_ANALYZED_COLUMNS]}
    return [c for c in usable if c.name in keep]


def rank_predictors(ds: TypedDataset, outcome: ColumnInfo, limit: int = 6) -> list[str]:
    """Predictors most strongly (and significantly) related to `outcome`, best first."""
    scored = []
    for column in analysis_pool(ds):
        if column.name == outcome.name:
            continue
        result = analyze_pair(ds, outcome, column)
        if is_informative(result):
            scored.append((result["strength"], column.name))
    return [name for _, name in sorted(scored, reverse=True)[:limit]]


def quality_notes(ds: TypedDataset) -> list[dict]:
    notes = []
    gappy = sorted((c for c in ds.columns if c.n and c.n_missing / c.n > 0.05), key=lambda c: -c.n_missing)
    if gappy:
        notes.append({"tone": "warning", "key": "ins.missing", "columns": [[c.name, round(100 * c.n_missing / c.n)] for c in gappy[:4]]})
    skewed = []
    for c in ds.usable_columns():
        if c.type == "numeric":
            summary = numeric_summary(ds.numeric[c.name])
            if summary and abs(summary["skew"]) > 1.2:
                skewed.append(c.name)
    if skewed:
        notes.append({"tone": "warning", "key": "ins.skewed", "columns": skewed[:3]})
    ignored = [c.name for c in ds.columns if not c.usable]
    if ignored:
        notes.append({"tone": "info", "key": "ins.ignored", "columns": ignored})
    return notes


def relations(ds: TypedDataset) -> list[dict]:
    pool = analysis_pool(ds)
    found = []
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            result = analyze_pair(ds, a, b)
            if result["kind"] != "none" and result["p"] < 0.01 and result["strength"] >= 0.15:
                found.append({"a": a.name, "b": b.name, "kind": result["kind"], "strength": result["strength"],
                              "r": result.get("r"), "num": result.get("num"), "cat": result.get("cat")})
    return sorted(found, key=lambda r: -r["strength"])[:10]


def suggestions(ds: TypedDataset) -> list[dict]:
    """One model per numeric/binary outcome with its strongest predictors, ranked by fit.
    Later columns get a small boost because outcomes usually sit at the end of a table."""
    pool = analysis_pool(ds)
    outcomes = [c for c in pool if c.type in ("numeric", "binary")][-MAX_OUTCOMES:]
    candidates = []
    for outcome in outcomes:
        xs = rank_predictors(ds, outcome, 5)
        if not xs:
            continue
        model = fit_model(ds, ModelSpec(y=outcome.name, x=xs))
        if "error" in model:
            continue
        score = model["fit"].get("r2") if model["family"] == "linear" else model["fit"].get("pseudo")
        if score is not None and np.isfinite(score) and score > 0.03:
            candidates.append({"y": outcome.name, "xs": xs, "score": float(score), "method": model["method"]})
    last = max(1, len(ds.columns) - 1)
    position = {c.name: i for i, c in enumerate(ds.columns)}
    candidates.sort(key=lambda s: -s["score"] * (0.4 + 0.6 * position[s["y"]] / last))
    kept: list[dict] = []
    for s in candidates:                         # drop mirror images: A explained by B and B by A
        if not any(k["y"] in s["xs"] and s["y"] in k["xs"] for k in kept):
            kept.append(s)
    return kept[:6]


def overview_key(ds: TypedDataset) -> str:
    return cache.make_key("overview", *ds.cache_id)


def overview(ds: TypedDataset) -> dict:
    return cache.cached(overview_key(ds), lambda: {"quality": quality_notes(ds), "relations": relations(ds), "suggestions": suggestions(ds)})


def cached_overview(ds: TypedDataset) -> dict | None:
    return cache.get_json(overview_key(ds))
