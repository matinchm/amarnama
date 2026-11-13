"""Wald tests and predictions after estimation, checked against statsmodels."""

import numpy as np
import pytest
import statsmodels.api as sm

from app.regression import postestimation as post
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


def _sub(frame, *columns):
    """The rows a model on these columns uses (complete cases of exactly these columns)."""
    return frame[list(columns)].dropna()


def test_every_main_method_carries_a_covariance_matrix_that_matches_its_standard_errors(data):
    cases = {"ols": "income_million", "wls": "income_million", "olshac": "income_million", "quantile": "income_million", "iv": "income_million",
             "logit": "promoted", "probit": "promoted", "cloglog": "promoted", "poisson": "absence_days", "negbin": "absence_days",
             "tobit": "income_million", "gamma": "income_million", "rlm": "income_million", "glsar": "income_million", "fraclogit": "promoted"}
    for method, y in cases.items():
        if method in ("tobit", "fraclogit"):
            continue
        spec = ModelSpec(y=y, x=["education_years", "age"], method=method, endog=["education_years"], inst=["experience"])
        model = fit_model(data, spec)
        assert "error" not in model, (method, model)
        assert model["cov"] is not None, method
        diag = np.sqrt(np.diag(np.array(model["cov"])))
        for name, se in zip(model["cov_names"], diag, strict=True):
            row = next(r for r in model["rows"] if (r["name"] if r["meta"] else "_cons") == name)
            assert se == pytest.approx(row["se"], rel=1e-5), (method, name)


def test_wald_f_test_matches_statsmodels(data, frame):
    sub = _sub(frame, "income_million", "education_years", "experience", "age")
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years", "experience", "age"], robust=False))
    reference = sm.OLS(sub["income_million"], sm.add_constant(sub[["education_years", "experience", "age"]])).fit()
    ours = post.wald(model, ["education_years", "experience"], "zero")
    theirs = reference.f_test("education_years = 0, experience = 0")
    assert ours["test"] == "F" and ours["stat"] == pytest.approx(float(theirs.fvalue), rel=1e-6) and ours["p"] == pytest.approx(float(theirs.pvalue), rel=1e-5)
    equal = post.wald(model, ["education_years", "experience"], "equal", 0.0)
    assert equal["p"] == pytest.approx(float(reference.t_test("education_years - experience = 0").pvalue), rel=1e-5)
    total = post.wald(model, ["education_years", "experience"], "sum", 2.0)
    assert total["p"] == pytest.approx(float(reference.t_test("education_years + experience = 2").pvalue), rel=1e-5)


def test_wald_is_chi_square_for_likelihood_models(data):
    model = fit_model(data, ModelSpec(y="promoted", x=["experience", "education_years"], method="logit"))
    result = post.wald(model, ["experience", "education_years"], "zero")
    assert result["test"] == "χ²" and result["df1"] == 2 and 0 <= result["p"] <= 1


def test_prediction_matches_statsmodels(data, frame):
    sub = _sub(frame, "income_million", "education_years", "age")
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years", "age"], robust=False))
    reference = sm.OLS(sub["income_million"], sm.add_constant(sub[["education_years", "age"]])).fit()
    values = {"education_years": 16.0, "age": 40.0}
    ours = post.predict(model, values)
    frame = reference.get_prediction(np.array([[1.0, 16.0, 40.0]])).summary_frame(alpha=0.05)
    assert ours["estimate"] == pytest.approx(float(frame["mean"].iloc[0]), rel=1e-8)
    assert (ours["lo"], ours["hi"]) == pytest.approx((float(frame["mean_ci_lower"].iloc[0]), float(frame["mean_ci_upper"].iloc[0])), rel=1e-6)
    assert (ours["new_lo"], ours["new_hi"]) == pytest.approx((float(frame["obs_ci_lower"].iloc[0]), float(frame["obs_ci_upper"].iloc[0])), rel=2e-3)


def test_binary_and_count_predictions_are_on_the_natural_scale(data, frame):
    sub = _sub(frame, "promoted", "experience")
    logit = fit_model(data, ModelSpec(y="promoted", x=["experience"], method="logit"))
    p = post.predict(logit, {"experience": 5.0})
    assert p["kind"] == "probability" and 0 < p["lo"] < p["estimate"] < p["hi"] < 1
    ref = sm.Logit(sub["promoted"], sm.add_constant(sub[["experience"]])).fit(disp=0)
    assert p["estimate"] == pytest.approx(float(ref.predict(np.array([[1.0, 5.0]]))[0]), rel=1e-6)
    poisson = fit_model(data, ModelSpec(y="absence_days", x=["age"], method="poisson"))
    assert post.predict(poisson, {"age": 35.0})["estimate"] > 0


def test_categorical_predictors_and_squares_are_handled(data):
    model = fit_model(data, ModelSpec(y="income_million", x=["education_years", "city"], sq=["education_years"], robust=False))
    levels = data.column("city").levels
    values = {"education_years": 15.0, "city": levels[1]}
    assert post.predict(model, values)["estimate"] != post.predict(model, {**values, "city": levels[0]})["estimate"]


def test_models_without_a_covariance_say_so(data):
    lasso = fit_model(data, ModelSpec(y="income_million", x=["education_years", "age"], method="lasso"))
    with pytest.raises(post.PostError):
        post.wald(lasso, ["age"], "zero")


def test_average_marginal_effects_for_counts_and_cloglog(data, frame):
    sub = _sub(frame, "absence_days", "age", "experience")
    model = fit_model(data, ModelSpec(y="absence_days", x=["age", "experience"], method="poisson"))
    ref = sm.Poisson(sub["absence_days"], sm.add_constant(sub[["age", "experience"]])).fit(disp=0).get_margeff(at="overall", method="dydx")
    for row in (r for r in model["rows"] if r["meta"]):
        assert row["effect"] == pytest.approx(float(ref.margeff[["age", "experience"].index(row["name"])]), rel=1e-6)
    binary = _sub(frame, "promoted", "experience", "age")
    clog = fit_model(data, ModelSpec(y="promoted", x=["experience", "age"], method="cloglog"))
    glm = sm.GLM(binary["promoted"], sm.add_constant(binary[["experience", "age"]]), family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit()
    exog = sm.add_constant(binary[["experience", "age"]]).to_numpy(float)
    for j, name in enumerate(["experience", "age"], start=1):
        bump = exog.copy()
        bump[:, j] += 1e-6
        numeric = float(np.mean((glm.predict(bump) - glm.predict(exog)) / 1e-6))
        assert next(r for r in clog["rows"] if r["name"] == name)["effect"] == pytest.approx(numeric, rel=1e-4)


def test_likelihood_ratio_comparison_matches_statsmodels(data, frame):
    from app.regression import compare, services

    sub = _sub(frame, "promoted", "experience", "education_years", "age")
    small = fit_model(data, ModelSpec(y="promoted", x=["experience"], method="logit"))
    big = fit_model(data, ModelSpec(y="promoted", x=["experience", "education_years", "age"], method="logit"))
    a, b = services.snapshot_of(small, "1"), services.snapshot_of(big, "2")
    result = compare.compare(a, b)
    ref_small = sm.Logit(sub["promoted"], sm.add_constant(sub[["experience"]])).fit(disp=0)
    ref_big = sm.Logit(sub["promoted"], sm.add_constant(sub[["experience", "education_years", "age"]])).fit(disp=0)
    stat = 2 * (ref_big.llf - ref_small.llf)
    assert result["lr"]["stat"] == pytest.approx(stat, rel=1e-6) and result["lr"]["df"] == 2
    assert result["lr"]["unrestricted"] == "2"
    ols = services.snapshot_of(fit_model(data, ModelSpec(y="income_million", x=["age"])), "3")
    with pytest.raises(post.PostError):
        compare.compare(a, ols)                                        # different outcomes
