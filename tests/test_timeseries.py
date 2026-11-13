"""ARIMAX, VAR, ARDL and ECM recover what simulated series are built to contain."""

import numpy as np
import pandas as pd
import pytest

from app.datasets.typing import type_dataset
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


def _typed(frame):
    return type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})


def _row(model, name):
    return next(r for r in model["rows"] if r["name"] == name)


@pytest.fixture(scope="module")
def ar_data():
    rng = np.random.default_rng(11)
    n = 400
    x = rng.normal(size=n)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + rng.normal()
    return pd.DataFrame({"year": np.arange(1300, 1300 + n), "x": x, "y": 1 + 2 * x + e})


def test_arima_recovers_the_slope_and_the_ar_coefficient(ar_data):
    model = fit_model(_typed(ar_data), ModelSpec(y="y", x=["x"], method="arima", time="year", ar=1, ma=0))
    assert "error" not in model, model
    assert _row(model, "x")["b"] == pytest.approx(2.0, abs=0.15)
    assert _row(model, "AR(1)")["b"] == pytest.approx(0.6, abs=0.1)
    assert model["fit"]["order"] == "(1,0,0)"


def test_arima_chooses_the_order_by_aic_when_left_empty(ar_data):
    model = fit_model(_typed(ar_data), ModelSpec(y="y", x=["x"], method="arima", time="year"))
    assert model["fit"]["order"].startswith("(1,")
    assert any(w["key"] == "warn.arimaAuto" for w in model["warnings"])


def test_arima_result_does_not_depend_on_row_order(ar_data):
    shuffled = ar_data.sample(frac=1, random_state=3).reset_index(drop=True)
    spec = ModelSpec(y="y", x=["x"], method="arima", time="year", ar=1, ma=0)
    a, b = fit_model(_typed(ar_data), spec), fit_model(_typed(shuffled), spec)
    assert _row(a, "AR(1)")["b"] == pytest.approx(_row(b, "AR(1)")["b"], rel=1e-6)


def test_var_reports_the_y_equation_and_granger_tests():
    rng = np.random.default_rng(12)
    n = 300
    x, y = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + rng.normal()
        y[t] = 0.4 * y[t - 1] + 0.6 * x[t - 1] + rng.normal()
    model = fit_model(_typed(pd.DataFrame({"year": np.arange(1000, 1000 + n), "x": x, "y": y})), ModelSpec(y="y", x=["x"], method="var", time="year", lags=1))
    assert "error" not in model, model
    assert _row(model, "x (t−1)")["b"] == pytest.approx(0.6, abs=0.15)
    assert _row(model, "y (t−1)")["b"] == pytest.approx(0.4, abs=0.15)
    granger = next(j for j in model["joint_tests"] if j["name"].startswith("x"))
    assert granger["p"] < 0.001


def test_ardl_bounds_test_finds_the_long_run_relation_and_ecm_the_adjustment():
    rng = np.random.default_rng(13)
    n = 300
    x = np.cumsum(rng.normal(size=n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] - 0.4 * (y[t - 1] - 1.5 * x[t - 1]) + rng.normal() * 0.5
    frame = pd.DataFrame({"year": np.arange(1000, 1000 + n), "x": x, "y": y})
    ardl = fit_model(_typed(frame), ModelSpec(y="y", x=["x"], method="ardl", time="year"))
    assert "error" not in ardl, ardl
    assert any(w["key"] == "warn.bounds.cointegrated" for w in ardl["warnings"])
    ecm = fit_model(_typed(frame), ModelSpec(y="y", x=["x"], method="ecm", time="year"))
    assert "error" not in ecm, ecm
    adjustment = next(r for r in ecm["rows"] if r["name"].startswith("y") and "t−1" in r["name"])
    assert adjustment["b"] == pytest.approx(-0.4, abs=0.15)
