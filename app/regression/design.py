"""Design matrix construction shared by every method.

A predictor is {"name", "values", "meta"} where meta describes its origin:
  {"kind": "numeric" | "dummy" | "term", "source": column name, "reference"?, "level"?}
Categorical columns become one dummy per non-reference level (the most frequent level is the reference).
"""

import numpy as np

from app.datasets.typing import ColumnInfo, TypedDataset


def build_predictors(ds: TypedDataset, columns: list[ColumnInfo], outcome: ColumnInfo) -> list[dict]:
    predictors = []
    for col in columns:
        if col.name == outcome.name or not col.usable:
            continue
        if col.type in ("numeric", "ordinal"):
            predictors.append({"name": col.name, "values": ds.numeric[col.name], "meta": {"kind": "numeric", "source": col.name}})
        elif col.type == "binary":
            predictors.append({"name": f"{col.name} = {col.levels[1]}", "values": ds.numeric[col.name],
                               "meta": {"kind": "dummy", "source": col.name, "reference": col.levels[0], "level": col.levels[1]}})
        else:
            labels = ds.categories[col.name]
            reference, *others = col.levels
            for level in others:
                values = np.array([np.nan if v is None else float(v == level) for v in labels])
                predictors.append({"name": f"{col.name} = {level}", "values": values,
                                   "meta": {"kind": "dummy", "source": col.name, "reference": reference, "level": level}})
    return predictors


def build_terms(ds: TypedDataset, squares: list[ColumnInfo], interaction: tuple[ColumnInfo, ColumnInfo] | None) -> list[dict]:
    terms = [{"name": f"{c.name}²", "values": ds.numeric[c.name] ** 2, "meta": {"kind": "term", "source": c.name}} for c in squares]
    if interaction:
        a, b = interaction
        terms.append({"name": f"{a.name} × {b.name}", "values": ds.numeric[a.name] * ds.numeric[b.name],
                      "meta": {"kind": "term", "source": a.name}})
    return terms


def complete_rows(arrays: list[np.ndarray]) -> np.ndarray:
    """Boolean mask of rows where every array has a finite value."""
    mask = np.ones(len(arrays[0]), dtype=bool)
    for a in arrays:
        mask &= np.isfinite(a)
    return mask


def dependent_columns(matrix: np.ndarray) -> list[int]:
    """Columns (of predictors, intercept excluded) that are linear combinations of earlier ones or constant."""
    n = matrix.shape[0]
    kept = [np.ones(n)]
    dependent = []
    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        scale = np.sqrt(np.mean(col**2)) or 1.0
        candidate = np.column_stack([*kept, col / scale])
        if np.linalg.matrix_rank(candidate, tol=1e-8 * np.sqrt(n)) < candidate.shape[1]:
            dependent.append(j)
        else:
            kept.append(col / scale)
    return dependent
