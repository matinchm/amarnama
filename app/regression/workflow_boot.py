"""Bootstrap of the whole decision workflow ("honest intervals").

The advisor chooses an estimator from diagnostic tests computed on the same data. The standard errors of the chosen estimator
ignore that selection. This module repeats the *entire* procedure on every bootstrap sample (re-run the tests the user had run,
ask the advisor, fit what it recommends) and reports the distribution of the final estimates, so the intervals include the
selection step (Efron 2014, "Estimation and accuracy after model selection"; Leeb and Potscher 2005 explain why the problem exists).

Resampling follows the structure of the data:
  * cross-section: rows with replacement;
  * time series (a time variable, no entity): moving blocks of length ceil(n^(1/3)) over time-ordered rows;
  * panel (an entity): whole entities with replacement (a cluster bootstrap), each draw becomes a distinct unit.

This is a heuristic with no general proof; the result says so. It reports the share of resamples that chose each estimator."""

import math

import numpy as np
import pandas as pd

from app.core import cache
from app.datasets.timeaxis import time_values
from app.datasets.typing import TypedDataset, type_dataset
from app.hypothesis import runner
from app.regression import advisor
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec

NO_INFERENCE = frozenset({"lasso", "ridge", "enet"})
DEFAULT_B = 199


def overrides_of(ds: TypedDataset) -> dict:
    """Type overrides that reproduce the typing of `ds` on a resampled frame."""
    kept = {"numeric": "numeric", "ordinal": "ordinal", "categorical": "categorical", "id": "ignore"}
    # fix every column to the type it has on the original data: a resample with few distinct values must not turn a numeric
    # outcome into an ordinal one (which would silently change the model the workflow fits)
    types = {c.name: c.forced if c.forced != "auto" else kept[c.type] for c in ds.columns if c.forced != "auto" or c.type in kept}
    return {"types": types, "positive": {c.name: c.levels[1] for c in ds.columns if c.type == "binary" and len(c.levels) == 2}}


def resample(ds: TypedDataset, spec: ModelSpec, rng: np.random.Generator) -> tuple[pd.DataFrame, ModelSpec]:
    frame = ds.frame
    n = len(frame)
    if spec.entity and spec.entity in frame.columns:
        keys = frame[spec.entity].astype(str).to_numpy()
        units = np.unique(keys)
        draws = rng.choice(units, size=len(units), replace=True)
        parts = []
        for i, unit in enumerate(draws):
            part = frame[keys == unit].copy()
            part[spec.entity] = f"{unit}#{i}"
            parts.append(part)
        return pd.concat(parts, ignore_index=True), spec
    if spec.time:
        stamps = time_values(ds, spec.time)
        order = np.argsort(np.where(np.isfinite(stamps), stamps, np.inf), kind="stable") if stamps is not None else np.arange(n)
        ordered = frame.iloc[order].reset_index(drop=True)
        length = max(1, math.ceil(n ** (1 / 3)))
        starts = rng.integers(0, max(1, n - length + 1), size=math.ceil(n / length))
        index = np.concatenate([np.arange(s, min(s + length, n)) for s in starts])[:n]
        sample = ordered.iloc[index].reset_index(drop=True)
        sample[spec.time] = np.arange(len(sample), dtype=float)          # the blocks are glued into a new series
        return sample, spec
    return frame.iloc[rng.integers(0, n, size=n)].reset_index(drop=True), spec


def workflow_estimate(ds: TypedDataset, spec: ModelSpec, test_ids: list[str]) -> dict | None:
    """One pass of the workflow on `ds`: re-run the tests, take the advisor's first inferential recommendation, fit it."""
    with cache.in_memory():
        for test_id in test_ids:
            runner.run_and_store(ds, spec, None, test_id)
        items = advisor._recommend(ds, ds.column(spec.y), spec)
    chosen = next((i for i in items if i["id"] not in NO_INFERENCE), None)
    if chosen is None:
        return None
    fitted_spec = spec.model_copy(update={"method": chosen["id"], "robust": True if chosen["flags"].get("robust") else None})
    model = fit_model(ds, fitted_spec)
    if "error" in model:
        return None
    label = chosen["id"] + ("+robust" if chosen["flags"].get("robust") else "")
    return {"method": label, "coef": {r["name"]: r["b"] for r in model["rows"] if r["meta"]}, "se": {r["name"]: r["se"] for r in model["rows"] if r["meta"]}}


def bootstrap_workflow(ds: TypedDataset, spec: ModelSpec, *, B: int = DEFAULT_B, seed: int = 0, test_ids: list[str] | None = None) -> dict:
    """Original workflow estimate, bootstrap SEs and intervals for every predictor, and the selection distribution."""
    ids = list(test_ids) if test_ids is not None else []
    original = workflow_estimate(ds, spec, ids)
    if original is None:
        return {"error": {"key": "err.noConverge", "params": {}}}
    rng = np.random.default_rng(seed)
    overrides = overrides_of(ds)
    draws: dict[str, list[float]] = {name: [] for name in original["coef"]}
    methods: list[str] = []
    failed = 0
    for b in range(B):
        sample, sample_spec = resample(ds, spec, rng)
        sample_ds = type_dataset(sample, dataset_id=f"{ds.dataset_id}#boot", version=ds.version, name=ds.name, is_sample=False, overrides=overrides)
        try:
            result = workflow_estimate(sample_ds, sample_spec, ids)
        except Exception:                                   # a degenerate resample (one level left, singular design) is counted, not fatal
            result = None
        if result is None:
            failed += 1
            continue
        methods.append(result["method"])
        for name in draws:
            draws[name].append(result["coef"].get(name, np.nan))
    coefficients = {}
    for name, values in draws.items():
        arr = np.array(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        estimate = original["coef"][name]
        if len(arr) < 20:
            continue
        lo, hi = np.quantile(arr, [0.025, 0.975])
        coefficients[name] = {"estimate": estimate, "model_se": original["se"][name], "boot_se": float(np.std(arr, ddof=1)),
                              "percentile": [float(lo), float(hi)], "basic": [float(2 * estimate - hi), float(2 * estimate - lo)], "n": int(len(arr))}
    shares = pd.Series(methods).value_counts(normalize=True) if methods else pd.Series(dtype=float)
    return {"B": B, "ok": B - failed, "failed": failed, "original_method": original["method"], "tests_rerun": ids, "coefficients": coefficients,
            "selection": [{"method": m, "share": float(s)} for m, s in shares.items()], "seed": seed}
