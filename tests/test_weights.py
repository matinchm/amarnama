"""Probability weights: closed forms, replication equivalence and the weighted sandwich."""

import numpy as np
import pandas as pd
import pytest

from app.datasets.typing import type_dataset
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


def _typed(frame):
    return type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={"types": {"w": "numeric"}})


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(61)
    n = 400
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    w = rng.integers(1, 6, size=n).astype(float) + rng.random(n)
    p = 1 / (1 + np.exp(-(0.3 + 0.8 * x1 - 0.5 * x2)))
    return pd.DataFrame({"x1": x1, "x2": x2, "w": w, "y": 1 + 2 * x1 - x2 + rng.normal(size=n) * (1 + 0.5 * np.abs(x1)),
                         "b": (rng.random(n) < p).astype(int), "c": rng.poisson(np.exp(0.2 + 0.3 * x1 - 0.2 * x2))})


def test_weighted_ols_matches_the_closed_form(frame):
    model = fit_model(_typed(frame), ModelSpec(y="y", x=["x1", "x2"], weight="w"))
    X = np.column_stack([np.ones(len(frame)), frame["x1"], frame["x2"]])
    w, y = frame["w"].to_numpy(), frame["y"].to_numpy()
    n, k = X.shape
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = bread @ X.T @ (w * y)
    e = y - X @ beta
    cov = n / (n - k) * bread @ (X.T @ (X * (w**2 * e**2)[:, None])) @ bread
    assert model["se_type"] == "robust"
    for row, b, se in zip(model["rows"], beta, np.sqrt(np.diag(cov)), strict=True):
        assert row["b"] == pytest.approx(b, rel=1e-9) and row["se"] == pytest.approx(se, rel=1e-6)


@pytest.mark.parametrize("method", ["logit", "probit", "poisson"])
def test_equal_weights_reproduce_the_unweighted_coefficients_and_integer_weights_equal_repeated_rows(frame, method):
    y = {"logit": "b", "probit": "b", "poisson": "c"}[method]
    base = frame.copy()
    base["w"] = 1.0
    weighted = fit_model(_typed(base), ModelSpec(y=y, x=["x1", "x2"], method=method, weight="w"))
    plain = fit_model(_typed(base), ModelSpec(y=y, x=["x1", "x2"], method=method))
    for a, b in zip(weighted["rows"], plain["rows"], strict=True):
        assert a["b"] == pytest.approx(b["b"], rel=1e-6)
    counts = pd.Series(np.random.default_rng(62).integers(1, 4, size=len(frame)), index=frame.index)
    with_w = frame.assign(w=counts.astype(float))
    repeated = frame.loc[frame.index.repeat(counts)].reset_index(drop=True).assign(w=1.0)
    a = fit_model(_typed(with_w), ModelSpec(y=y, x=["x1", "x2"], method=method, weight="w"))
    b = fit_model(_typed(repeated), ModelSpec(y=y, x=["x1", "x2"], method=method))
    for ra, rb in zip(a["rows"], b["rows"], strict=True):
        assert ra["b"] == pytest.approx(rb["b"], rel=1e-5)


def test_weighted_logit_sandwich_matches_a_direct_computation(frame):
    model = fit_model(_typed(frame), ModelSpec(y="b", x=["x1", "x2"], method="logit", weight="w"))
    X = np.column_stack([np.ones(len(frame)), frame["x1"], frame["x2"]])
    y, w = frame["b"].to_numpy(float), frame["w"].to_numpy()
    beta = np.array([r["b"] for r in model["rows"]])
    p = 1 / (1 + np.exp(-X @ beta))
    bread = np.linalg.inv((X * (w * p * (1 - p))[:, None]).T @ X)
    scores = (y - p)[:, None] * X
    meat = (scores * (w[:, None])).T @ (scores * w[:, None])
    cov = len(y) / (len(y) - 1) * bread @ meat @ bread
    for row, se in zip(model["rows"], np.sqrt(np.diag(cov)), strict=True):
        assert row["se"] == pytest.approx(se, rel=1e-5)
    score = X.T @ (w * (y - p))
    assert np.max(np.abs(score)) < 1e-6                                    # the weighted score equation holds at the estimate


def test_unsupported_methods_and_bad_columns_are_explained(frame):
    ds = _typed(frame)
    assert fit_model(ds, ModelSpec(y="y", x=["x1"], method="quantile", weight="w"))["error"]["key"] == "err.weightMethod"
    assert fit_model(ds, ModelSpec(y="y", x=["x1"], weight="nope"))["error"]["key"] == "err.weightColumn"
