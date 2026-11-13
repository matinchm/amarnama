"""The engine must match statsmodels on the same design."""

import numpy as np
import pytest
import statsmodels.api as sm

from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


def _row(model, name):
    return next(r for r in model["rows"] if r["name"] == name)


def test_ols_matches_statsmodels(data, frame):
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years", "age"], robust=False))
    assert "error" not in model
    sub = frame[["income_million", "education_years", "age"]].dropna()
    reference = sm.OLS(sub["income_million"], sm.add_constant(sub[["education_years", "age"]])).fit()
    assert _row(model, "education_years")["b"] == pytest.approx(reference.params["education_years"], rel=1e-8)
    assert _row(model, "education_years")["se"] == pytest.approx(reference.bse["education_years"], rel=1e-6)
    assert model["fit"]["r2"] == pytest.approx(reference.rsquared, rel=1e-8)
    assert model["n"] == len(sub)


def test_robust_errors_are_hc1(data, frame):
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years"], robust=True))
    sub = frame[["income_million", "education_years"]].dropna()
    reference = sm.OLS(sub["income_million"], sm.add_constant(sub[["education_years"]])).fit(cov_type="HC1")
    assert _row(model, "education_years")["se"] == pytest.approx(reference.bse["education_years"], rel=1e-6)
    assert model["se_type"] == "robust"


def test_binary_outcome_defaults_to_logit_with_odds_ratios(data):
    model = fit_model(data, ModelSpec(y="promoted", x=["experience", "education_years"]))
    assert model["method"] == "logit"
    row = _row(model, "experience")
    assert row["ratio"] == pytest.approx(np.exp(row["b"]))
    assert 0.5 <= model["fit"]["auc"] <= 1


def test_linear_probability_model_forces_robust(data):
    model = fit_model(data, ModelSpec(y="promoted", x=["experience"], method="ols"))
    assert model["lpm"] and model["se_type"] == "robust"


@pytest.mark.parametrize("method,y", [("poisson", "absence_days"), ("negbin", "absence_days"), ("quantile", "income_million"),
                                      ("lasso", "income_million"), ("ridge", "income_million"), ("ologit", "job_satisfaction"),
                                      ("mlogit", "city"), ("probit", "promoted")])
def test_every_method_estimates(data, method, y):
    model = fit_model(data, ModelSpec(y=y, x=["education_years", "weekly_hours"], method=method))
    assert "error" not in model, model.get("error")
    assert model["method"] == method
    assert model["rows"]


def test_fixed_effects_and_iv(data):
    fe = fit_model(data, ModelSpec(y="income_million", x=["weekly_hours"], method="fe", entity="city"))
    assert "error" not in fe and fe["se_type"] == "cluster"
    iv = fit_model(data, ModelSpec(y="income_million", x=["education_years", "weekly_hours"], method="iv",
                                   endog=["education_years"], inst=["age"]))
    assert "error" not in iv and iv["fit"]["firstStageF"] > 0


def test_joint_test_for_categorical_predictor(data):
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years", "city"]))
    assert [j["name"] for j in model["joint_tests"]] == ["city"]


def test_no_predictors_is_an_error(data):
    assert fit_model(data, ModelSpec(y="income_million", x=[]))["error"]["key"] == "err.noPredictors"


def test_squared_term_on_large_numbers_keeps_the_intercept():
    """Advertising spend in the tens of millions makes x² about 10^15 times the intercept column.
    The fit must still match ordinary least squares computed on well-scaled columns."""
    import pandas as pd

    from app.datasets.typing import type_dataset

    rng = np.random.default_rng(3)
    x = np.geomspace(1.5e5, 5.6e7, 22)
    y = 1.7e7 + 52.8 * x + 2.2e-7 * x**2 + rng.normal(0, 2e7, 22)
    ds = type_dataset(pd.DataFrame({"spend": x, "value_added": y}), dataset_id="big", version=1, name="big", is_sample=False, overrides={})
    model = fit_model(ds, ModelSpec(y="value_added", x=["spend"], sq=["spend"]))

    scaled = np.column_stack([np.ones(22), x / 1e6, (x / 1e6) ** 2])
    expected = np.linalg.lstsq(scaled, y, rcond=None)[0] / np.array([1, 1e6, 1e12])      # back to original units
    got = [row["b"] for row in model["rows"]]
    assert got == pytest.approx(list(expected), rel=1e-6)
    reference = sm.OLS(y, scaled).fit()
    assert model["fit"]["r2"] == pytest.approx(reference.rsquared, rel=1e-9)
    assert model["fit"]["aic"] == pytest.approx(reference.aic, rel=1e-9)
    assert model["rows"][2]["se"] == pytest.approx(reference.bse[2] / 1e12, rel=1e-6)


@pytest.mark.parametrize("method", ["poisson", "logit", "quantile"])
def test_large_regressors_match_a_well_scaled_fit(method):
    """Same coefficients (in original units) whether the regressors are in units or in millions."""
    import pandas as pd

    from app.datasets.typing import type_dataset

    rng = np.random.default_rng(5)
    x = rng.uniform(2e5, 5e7, 300)
    xs = x / 1e6
    y = {"poisson": rng.poisson(np.exp(1.0 + 0.03 * xs - 0.0002 * xs**2)),
         "logit": (rng.random(300) < 1 / (1 + np.exp(-(-1.0 + 0.12 * xs - 0.0008 * xs**2)))).astype(int),
         "quantile": 5e6 + 40 * x + 1e-7 * x**2 + rng.normal(0, 3e7, 300)}[method]
    ds = type_dataset(pd.DataFrame({"x": x, "y": y}), dataset_id="big2", version=1, name="big2", is_sample=False, overrides={})
    got = np.array([r["b"] for r in fit_model(ds, ModelSpec(y="y", x=["x"], sq=["x"], method=method))["rows"]])
    scaled = sm.add_constant(np.column_stack([xs, xs**2]))
    ref = {"poisson": lambda: sm.Poisson(y, scaled).fit(disp=0).params, "logit": lambda: sm.Logit(y, scaled).fit(disp=0).params,
           "quantile": lambda: sm.QuantReg(y, scaled).fit(q=0.5, max_iter=5000).params}[method]()
    assert np.all(np.isfinite(got))
    assert got == pytest.approx(ref / np.array([1, 1e6, 1e12]), rel=1e-3)


def test_ols_uses_robust_errors_by_default_from_50_observations(data, frame):
    auto = fit_model(data, ModelSpec(y="income_million", x=["education_years"]))
    classical = fit_model(data, ModelSpec(y="income_million", x=["education_years"], robust=False))
    sub = frame[["income_million", "education_years"]].dropna()
    reference = sm.OLS(sub["income_million"], sm.add_constant(sub[["education_years"]])).fit(cov_type="HC1")
    assert auto["se_type"] == "robust" and classical["se_type"] == "classic"
    assert _row(auto, "education_years")["se"] == pytest.approx(reference.bse["education_years"], rel=1e-6)
    assert _row(auto, "education_years")["b"] == pytest.approx(_row(classical, "education_years")["b"], rel=1e-12)


def test_classical_errors_are_the_automatic_choice_for_tiny_samples(data):
    from app.datasets.typing import type_dataset

    small = type_dataset(data.frame.head(30), dataset_id="t", version=1, name="t", is_sample=True, overrides={})
    assert fit_model(small, ModelSpec(y="income_million", x=["education_years"]))["se_type"] == "classic"
