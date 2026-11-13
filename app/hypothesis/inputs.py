"""Data preparation shared by all statistical tests: the model matrix, residuals of a quick OLS fit, the panel index."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

from app.datasets.timeaxis import time_values
from app.datasets.typing import ColumnInfo, TypedDataset
from app.regression import panel as panel_structure
from app.regression.design import build_predictors, complete_rows, dependent_columns
from app.regression.estimators.common import scaled_design

MAX_ROWS_SLOW = 5000          # tests that are slow on big data run on an evenly spaced subsample of this size
MAX_TS_ROWS = 20000           # time-series tests keep the order of the data, so they use the first rows instead of a sample


class Unavailable(Exception):
    """A test cannot run with the current selection. `key` is a dictionary key with the reason."""

    def __init__(self, key: str, **params):
        super().__init__(key)
        self.key, self.params = key, params


@dataclass
class TestInputs:
    ds: TypedDataset
    y: ColumnInfo | None
    xs: list[str]
    entity: str | None = None
    endog: list[str] = field(default_factory=list)
    inst: list[str] = field(default_factory=list)
    var: str | None = None                       # the variable for single-variable tests (default: the outcome)
    time: str | None = None                      # time variable: tests that depend on order sort by it
    _cache: dict = field(default_factory=dict)

    # ---- building blocks, memoised per request ----
    def numeric_y(self) -> ColumnInfo:
        if self.y is None or not self.y.usable:
            raise Unavailable("tst.needY")
        if not self.y.is_numeric:
            raise Unavailable("tst.needNumericY")
        return self.y

    def matrix(self, extra_names: list[str] | None = None, *, need_x: bool = True) -> dict:
        """{'y', 'X', 'names', 'predictors', 'mask', 'rows'} on complete rows; collinear columns removed."""
        key = ("matrix", tuple(extra_names or ()))
        if key in self._cache:
            return self._cache[key]
        y_col = self.y
        if y_col is None or not y_col.usable:
            raise Unavailable("tst.needY")
        columns = [c for c in (self.ds.column(n) for n in self.xs) if c and c.usable and c.name != y_col.name]
        if need_x and not columns:
            raise Unavailable("tst.needX")
        predictors = build_predictors(self.ds, columns, y_col)
        extras = [self.ds.numeric[n] for n in (extra_names or []) if n in self.ds.numeric]
        y_all = self.ds.numeric[y_col.name] if y_col.name in self.ds.numeric else np.full(self.ds.row_count, np.nan)
        time_all = time_values(self.ds, self.time)
        ent_all = self.entity_keys() if (self.entity and self.entity in self.ds.frame.columns and time_all is not None) else None
        ent_flag = None if ent_all is None else np.array([np.nan if k is None else 1.0 for k in ent_all])
        mask = complete_rows([y_all, *(p["values"] for p in predictors), *extras, *([time_all] if time_all is not None else []),
                              *([ent_flag] if ent_flag is not None else [])])
        if mask.sum() < 12 + len(predictors):
            raise Unavailable("tst.fewRows", n=int(mask.sum()))
        order = None
        if time_all is not None:
            st = panel_structure.structure(ent_all[mask] if ent_all is not None else None, time_all[mask])
            if not st.ok:
                raise Unavailable("tst.duplicatePeriod", count=st.duplicates)
            order = st.order
        take = (lambda a: a[mask][order]) if order is not None else (lambda a: a[mask])
        X = np.column_stack([take(p["values"]) for p in predictors]) if predictors else np.empty((int(mask.sum()), 0))
        if X.shape[1]:
            dep = set(dependent_columns(X))
            if dep:
                keep = [j for j in range(len(predictors)) if j not in dep]
                predictors, X = [predictors[j] for j in keep], X[:, keep]
        out = {"y": take(y_all), "X": X, "predictors": predictors, "names": [p["name"] for p in predictors], "mask": mask,
               "time_sorted": order is not None, "row_ids": np.where(mask)[0][order] if order is not None else np.where(mask)[0]}
        self._cache[key] = out
        return out

    def ols(self) -> dict:
        """Quick OLS on the scaled matrix: {'result', 'X' (with constant), 'y', 'resid', 'fitted', 'n', 'k', 'mat'}."""
        if "ols" in self._cache:
            return self._cache["ols"]
        self.numeric_y()
        mat = self.matrix()
        Xc, _ = scaled_design(mat["X"])
        result = sm.OLS(mat["y"], Xc).fit()
        out = {"result": result, "X": Xc, "y": mat["y"], "resid": np.asarray(result.resid), "fitted": np.asarray(result.fittedvalues),
               "n": len(mat["y"]), "k": Xc.shape[1], "mat": mat}
        self._cache["ols"] = out
        return out

    def series(self) -> tuple[str, np.ndarray]:
        """The variable for single-variable tests, in data order, without missing values."""
        name = self.var or (self.y.name if self.y else None)
        col = self.ds.column(name)
        if col is None or not col.is_numeric:
            raise Unavailable("tst.needNumericVar")
        values = self.ds.numeric[col.name]
        time_all = time_values(self.ds, self.time)
        if time_all is not None:
            keep = np.isfinite(values) & np.isfinite(time_all)
            values, stamps = values[keep], time_all[keep]
            if len(np.unique(stamps)) != len(stamps):
                raise Unavailable("tst.duplicatePeriod", count=int(len(stamps) - len(np.unique(stamps))))
            values = values[np.argsort(stamps, kind="stable")]
        else:
            values = values[np.isfinite(values)]
        if len(values) < 12:
            raise Unavailable("tst.fewRows", n=len(values))
        self._cache["series_n"] = len(values)
        return col.name, values

    def entity_keys(self) -> np.ndarray:
        if not self.entity or self.entity not in self.ds.frame.columns:
            raise Unavailable("tst.needEntity")
        return np.array([None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in self.ds.frame[self.entity].tolist()], dtype=object)

    def panel(self) -> dict:
        """y, X and an (entity, time) index on complete rows, sorted. Time is the declared time variable, or the order of
        appearance within each entity when none is given."""
        if "panel" in self._cache:
            return self._cache["panel"]
        self.numeric_y()
        keys = self.entity_keys()
        flag = np.array([np.nan if k is None else 1.0 for k in keys])
        mat = self.matrix([])
        keep = mat["mask"] & np.isfinite(flag)
        positions = np.where(keep[mat["mask"]])[0]                # rows of the matrix that have an entity
        row_ids = mat["row_ids"]                                    # original row of each matrix row (after time sorting)
        y = mat["y"][positions]
        X = mat["X"][positions]
        used = row_ids[positions]
        time_all = time_values(self.ds, self.time)
        st = panel_structure.structure(keys[used], time_all[used] if time_all is not None else None)
        if not st.ok:
            raise Unavailable("tst.duplicatePeriod", count=st.duplicates)
        if st.entities < 3:
            raise Unavailable("tst.fewEntities")
        order = st.order
        entities = pd.Series(keys[used][order])
        index = pd.MultiIndex.from_arrays([entities.to_numpy(), st.time_rank], names=["entity", "time"])
        exog = pd.DataFrame(X[order], index=index, columns=mat["names"])
        out = {"y": pd.Series(y[order], index=index, name="y"), "X": exog, "entities": st.entities, "n": len(y), "balanced": st.balanced}
        self._cache["panel"] = out
        return out

    def n_used(self) -> int | None:
        """Observations the last test used (from whatever was built for it)."""
        for key in ("ols", "panel"):
            if key in self._cache:
                return int(self._cache[key]["n"])
        for key, value in self._cache.items():
            if isinstance(key, tuple) and key and key[0] == "matrix":
                return int(len(value["y"]))
        return self._cache.get("series_n")

    def head(self, values: np.ndarray) -> np.ndarray:
        """The first MAX_TS_ROWS values: tests whose cost grows quickly with the length of a time series."""
        return values[:MAX_TS_ROWS]

    def subsample_index(self, n: int) -> np.ndarray:
        if n <= MAX_ROWS_SLOW:
            return np.arange(n)
        return np.linspace(0, n - 1, MAX_ROWS_SLOW).astype(int)
