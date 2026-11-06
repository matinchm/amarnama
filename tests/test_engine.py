"""The engine must match statsmodels on the same design."""

import numpy as np
import pytest
import statsmodels.api as sm

from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


def _row(model, name):
    return next(r for r in model["rows"] if r["name"] == name)


def test_ols_matches_statsmodels(data, frame):
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years", "age"]))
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
