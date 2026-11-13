"""The method list is complete and every method runs; a few are checked against independent fits."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from app.core.i18n import dictionary
from app.datasets.typing import type_dataset
from app.regression.engine import fit_model
from app.regression.methods import GROUP_ORDER, METHODS
from app.regression.presenter import interpretation, key_stats, model_summary
from app.regression.spec import ModelSpec


@pytest.fixture(scope="module")
def ds(frame):
    rng = np.random.default_rng(1)
    f = frame.copy()
    f["pos_income"] = np.exp(rng.normal(1, 0.5, len(f)))
    f["share"] = rng.beta(2, 5, len(f))
    f["counts"] = rng.poisson(3, len(f))
    f["spend"] = np.where(rng.random(len(f)) < 0.3, 0, rng.gamma(2, 3, len(f)))
    f["zinfl"] = np.where(rng.random(len(f)) < 0.4, 0, rng.poisson(4, len(f)))
    f["unit"] = rng.integers(0, 40, len(f)).astype(str)
    return type_dataset(f, dataset_id="t", version=1, name="t", is_sample=True, overrides={})


OUTCOMES = {
    "ols": "income_million", "wls": "income_million", "olshac": "income_million", "glsar": "income_million", "quantile": "income_million",
    "rlm": "income_million", "gausslog": "pos_income", "gamma": "pos_income", "invgauss": "pos_income", "fraclogit": "share", "beta": "share",
    "tobit": "spend", "fe": "income_million", "re": "income_million", "be": "income_million", "fd": "income_million", "iv": "income_million",
    "liml": "income_million", "gmm": "income_million", "lasso": "income_million", "ridge": "income_million", "enet": "income_million",
    "poisson": "counts", "negbin": "counts", "genpoisson": "counts", "zip": "zinfl", "logit": "promoted", "probit": "promoted",
    "arima": "income_million", "var": "income_million", "ardl": "income_million", "ecm": "income_million",
    "cloglog": "promoted", "ologit": "job_satisfaction", "oprobit": "job_satisfaction", "mlogit": "city",
}


def test_the_registry_and_the_test_table_agree():
    assert set(OUTCOMES) | {"zinb"} == set(METHODS)
    assert {m.group for m in METHODS.values()} <= set(GROUP_ORDER)


@pytest.mark.parametrize("method", sorted(OUTCOMES))
def test_every_method_estimates_and_reports(ds, method):
    spec = ModelSpec(y=OUTCOMES[method], x=["age", "education_years", "weekly_hours"], method=method, entity="unit", endog=["education_years"], inst=["experience"])
    model = fit_model(ds, spec)
    assert "error" not in model, model
    assert model["method"] == method
    assert all(np.isfinite(r["b"]) for r in model["rows"])
    assert model_summary(model) and key_stats(model) is not None and interpretation(model) is not None


def test_a_method_that_does_not_fit_the_outcome_says_so(ds):
    model = fit_model(ds, ModelSpec(y="income_million", x=["age"], method="logit"))
    assert model["error"]["key"] == "err.methodMismatch"
    model = fit_model(ds, ModelSpec(y="promoted", x=["age"], method="poisson"))
    assert model["error"]["key"] == "err.methodMismatch"


def test_panel_methods_ask_for_the_entity_and_iv_methods_for_instruments(ds):
    assert fit_model(ds, ModelSpec(y="income_million", x=["age"], method="re"))["error"]["key"] == "err.needEntity"
    assert fit_model(ds, ModelSpec(y="income_million", x=["age"], method="gmm"))["error"]["key"] == "err.needInstruments"


def test_robust_regression_matches_statsmodels(ds, frame):
    model = fit_model(ds, ModelSpec(y="income_million", x=["education_years"], method="rlm"))
    sub = frame[["income_million", "education_years"]].dropna()
    reference = sm.RLM(sub["income_million"], sm.add_constant(sub[["education_years"]]), M=sm.robust.norms.HuberT()).fit()
    row = next(r for r in model["rows"] if r["name"] == "education_years")
    assert row["b"] == pytest.approx(reference.params["education_years"], rel=1e-6)


def test_newey_west_keeps_the_ols_coefficients_and_changes_the_errors(ds):
    ols = fit_model(ds, ModelSpec(y="income_million", x=["education_years"]))
    hac = fit_model(ds, ModelSpec(y="income_million", x=["education_years"], method="olshac"))
    a, b = (next(r for r in m["rows"] if r["name"] == "education_years") for m in (ols, hac))
    assert a["b"] == pytest.approx(b["b"], rel=1e-9) and a["se"] != pytest.approx(b["se"], rel=1e-3)


def test_tobit_recovers_the_slope_of_censored_data():
    rng = np.random.default_rng(7)
    n = 4000
    x = rng.normal(size=n)
    latent = 1 + 2 * x + rng.normal(size=n) * 1.5
    frame = pd.DataFrame({"x": x, "y": np.maximum(latent, 0)})
    data = type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})
    model = fit_model(data, ModelSpec(y="y", x=["x"], method="tobit"))
    assert next(r for r in model["rows"] if r["name"] == "x")["b"] == pytest.approx(2.0, abs=0.15)
    ols = fit_model(data, ModelSpec(y="y", x=["x"]))
    assert next(r for r in ols["rows"] if r["name"] == "x")["b"] < 1.7          # OLS is attenuated by the censoring


def test_tobit_needs_censoring(ds):
    assert fit_model(ds, ModelSpec(y="income_million", x=["age"], method="tobit"))["error"]["key"] == "err.tobitNoCensoring"


def test_every_method_has_a_name_and_a_reason_in_both_languages():
    fa, en = dictionary("fa"), dictionary("en")
    for method in METHODS:
        for key in (f"method.{method}", f"why.{method}"):
            assert key in fa and key in en, key
    for group in GROUP_ORDER:
        assert f"mgroup.{group}" in fa
