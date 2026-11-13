"""Design matrix construction shared by every method.

A predictor is {"name", "values", "meta"} where meta describes its origin:
  {"kind": "numeric" | "dummy" | "term", "source": column name, "reference"?, "level"?}
Categorical columns become one dummy per non-reference level (the most frequent level is the reference).
"""

import numpy as np
import pandas as pd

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
            codes = pd.Categorical(ds.categories[col.name], categories=col.levels).codes   # -1 = missing
            reference, *others = col.levels
            for i, level in enumerate(others, start=1):
                values = np.where(codes < 0, np.nan, (codes == i).astype(float))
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
    scale = np.sqrt(np.mean(matrix**2, axis=0)) if n else np.ones(matrix.shape[1])
    scale[scale == 0] = 1.0
    # A = QR with orthonormal Q, so any column subset of A has the singular values of the same subset of R:
    # the greedy rank test runs on the small R instead of the n-row matrix.
    r = np.linalg.qr(np.column_stack([np.ones(n), matrix / scale]), mode="r")
    kept, dependent = [0], []
    for j in range(matrix.shape[1]):
        candidate = r[:, [*kept, j + 1]]
        singular = np.linalg.svd(candidate, compute_uv=False)
        # exact collinearity leaves a singular value at machine precision; merely strong collinearity (the classic Longley
        # data, polynomial terms) must stay in the model, so the cut-off is far below 1e-8
        if singular[-1] < 1e-11 * singular[0]:
            dependent.append(j)
        else:
            kept.append(j + 1)
    return dependent
