"""The Tests tab: every test runs or explains why not, and the verdicts are right on data built to trigger them."""

import numpy as np
import pandas as pd
import pytest

from app.core.i18n import dictionary
from app.datasets.typing import type_dataset
from app.hypothesis import runner
from app.hypothesis.catalog import BY_ID, GROUPS, SPEC, TESTS
from app.regression import advisor
from app.regression.spec import ModelSpec


def _dataset(frame: pd.DataFrame):
    return type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})


def _run(ds, test_id, **spec):
    return runner.run_test(BY_ID[test_id], runner.inputs_from(ds, ModelSpec(**spec), spec.get("var")))


@pytest.fixture(scope="module")
def noisy():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.uniform(1, 10, n)
    return _dataset(pd.DataFrame({"x": x, "z": rng.normal(size=n), "y_hetero": 2 * x + rng.normal(size=n) * x, "y_flat": 2 * x + rng.normal(size=n)}))


def test_every_test_runs_or_explains_why_not(data):
    spec = ModelSpec(y="income_million", x=["age", "education_years", "city"], entity="city", endog=["education_years"], inst=["experience"])
    results = runner.run_all(data, spec, None)
    assert results
    for test_id, result in results.items():
        assert result["status"] in ("ok", "unavailable"), (test_id, result)
        if result["status"] == "ok":
            assert result["problem"] in (True, False)
        else:
            assert result["reason"]["key"].startswith("tst.")


def test_tests_that_lack_inputs_are_not_run(data):
    assert set(runner.run_all(data, ModelSpec(y="income_million"), None)) <= {"adf", "kpss", "dagostino"}
    ready = runner.run_all(data, ModelSpec(y="income_million"), None)
    assert set(ready) <= {"adf", "kpss", "dagostino"}


def test_breusch_pagan_flags_only_heteroskedastic_errors(noisy):
    assert _run(noisy, "bp", y="y_hetero", x=["x"])["problem"] is True
    assert _run(noisy, "bp", y="y_flat", x=["x"])["problem"] is False


def test_durbin_watson_sees_autocorrelated_errors():
    rng = np.random.default_rng(1)
    e = np.zeros(300)
    for i in range(1, 300):
        e[i] = 0.8 * e[i - 1] + rng.normal()
    x = rng.normal(size=300)
    ds = _dataset(pd.DataFrame({"x": x, "y": 0.5 * x + e}))
    result = _run(ds, "dw", y="y", x=["x"])
    assert result["stat"] < 1.0 and result["problem"] is True
    assert _run(ds, "bg", y="y", x=["x"])["problem"] is True


def test_adf_does_not_reject_a_random_walk_but_rejects_noise():
    rng = np.random.default_rng(2)
    ds = _dataset(pd.DataFrame({"walk": np.cumsum(rng.normal(size=400)), "noise": rng.normal(size=400)}))
    assert _run(ds, "adf", y="walk")["problem"] is True       # unit root not rejected
    assert _run(ds, "adf", y="noise")["problem"] is False


def test_overdispersion_distinguishes_negative_binomial_from_poisson():
    rng = np.random.default_rng(11)
    n = 800
    x = rng.normal(size=n)
    mu = np.exp(1 + 0.3 * x)
    poisson = rng.poisson(mu)
    negbin = rng.negative_binomial(2, 2 / (2 + mu))
    ds = _dataset(pd.DataFrame({"x": x, "poisson": poisson, "negbin": negbin}))
    assert _run(ds, "overdispersion", y="negbin", x=["x"])["problem"] is True
    assert _run(ds, "overdispersion", y="poisson", x=["x"])["problem"] is False


def test_vif_flags_collinear_predictors():
    rng = np.random.default_rng(4)
    a = rng.normal(size=300)
    ds = _dataset(pd.DataFrame({"a": a, "b": a + rng.normal(size=300) * 0.05, "y": a + rng.normal(size=300)}))
    assert _run(ds, "vif", y="y", x=["a", "b"])["problem"] is True


def test_advisor_recommends_robust_errors_when_variance_is_not_constant(noisy):
    outcome = noisy.column("y_hetero")
    items = advisor._recommend(noisy, outcome, ModelSpec(y="y_hetero", x=["x"]))
    assert items[0]["id"] == "ols" and items[0]["flags"] == {"robust": True}
    assert "wls" in [i["id"] for i in items]
    flat = advisor._recommend(noisy, noisy.column("y_flat"), ModelSpec(y="y_flat", x=["x"]))
    assert flat[0]["id"] == "ols" and not flat[0]["flags"]


def test_advisor_uses_what_the_user_found_on_the_tests_tab(data, monkeypatch):
    spec = ModelSpec(y="income_million", x=["age"], entity="city")
    monkeypatch.setattr(advisor, "_stored", lambda ds, s, test_id: {"hausman": True}.get(test_id))
    items = advisor._recommend(data, data.column("income_million"), spec)
    assert items[0]["id"] == "fe" and items[0]["source"] == "test"


def test_every_test_has_its_texts_in_both_languages():
    fa, en = dictionary("fa"), dictionary("en")
    for test in TESTS:
        for part in ("name", "what", "stat", "problem", "ok", "h0", "h1"):
            assert f"tst.{test.id}.{part}" in en and f"tst.{test.id}.{part}" in fa, (test.id, part)
        assert test.group in GROUPS
        assert all(SPEC[test.id]), test.id           # formula, distribution and decision rule are written for every test
    for group in GROUPS:
        assert f"tst.group.{group}" in en and f"tst.group.{group}.help" in en


def test_decision_log_lists_the_recommendation_and_the_tests_the_user_ran(noisy, monkeypatch):
    from app.core import cache
    from app.regression import decisions

    store: dict = {}
    monkeypatch.setattr(cache, "get_json", lambda key: store.get(key))
    monkeypatch.setattr(cache, "set_json", lambda key, value, ttl=None: store.__setitem__(key, value))
    spec = ModelSpec(y="y_hetero", x=["x"])
    runner.run_and_store(noisy, spec, None, "bp")
    log = decisions.collect(noisy, spec)
    assert log["advisor_version"] == advisor.ADVISOR_VERSION
    assert log["recommended"][0]["id"] == "ols" and log["recommended"][0]["flags"] == {"robust": True}
    assert [t["id"] for t in log["tests"]] == ["bp"] and log["tests"][0]["problem"] is True
    assert log["chosen"] == "ols" and log["chosen_was_recommended"] is False       # robust errors were recommended, the spec has none
    robust = decisions.collect(noisy, ModelSpec(y="y_hetero", x=["x"], robust=True))
    assert robust["chosen_was_recommended"] is True


def test_run_all_adds_holm_adjusted_p_values(data):
    spec = ModelSpec(y="income_million", x=["age", "education_years", "weekly_hours"], entity="city")
    results = runner.run_all(data, spec, None)
    with_p = {k: r for k, r in results.items() if r["status"] == "ok" and r["p"] is not None}
    assert len(with_p) > 5 and all("p_adj" in r for r in with_p.values())
    assert all(r["p_adj"] >= r["p"] for r in with_p.values())
    assert all(r["n_tests"] == len(with_p) for r in with_p.values())


def test_adf_runs_on_very_short_series():
    rng = np.random.default_rng(15)
    ds = _dataset(pd.DataFrame({"y": np.cumsum(rng.normal(size=16)), "x": rng.normal(size=16)}))
    assert _run(ds, "adf", y="y")["status"] == "ok"


def test_chow_finds_a_break_in_the_middle_and_not_without_one():
    rng = np.random.default_rng(51)
    n = 300
    x = rng.normal(size=n)
    broken = np.where(np.arange(n) < n // 2, 1 + 2 * x, 4 - 1 * x) + rng.normal(size=n)
    stable = 1 + 2 * x + rng.normal(size=n)
    ds = _dataset(pd.DataFrame({"x": x, "broken": broken, "stable": stable}))
    assert _run(ds, "chow", y="broken", x=["x"])["problem"] is True
    assert _run(ds, "chow", y="stable", x=["x"])["problem"] is False
    assert _run(ds, "cusum", y="broken", x=["x"])["status"] == "ok"


def test_chow_matches_a_manual_computation():
    rng = np.random.default_rng(52)
    n = 120
    x = rng.normal(size=n)
    y = 1 + x + rng.normal(size=n)
    ds = _dataset(pd.DataFrame({"x": x, "y": y}))
    result = _run(ds, "chow", y="y", x=["x"])
    X = np.column_stack([np.ones(n), x])

    def rss(a, b):
        r = y[a:b] - X[a:b] @ np.linalg.lstsq(X[a:b], y[a:b], rcond=None)[0]
        return r @ r

    expected = ((rss(0, n) - rss(0, 60) - rss(60, n)) / 2) / ((rss(0, 60) + rss(60, n)) / (n - 4))
    assert result["stat"] == pytest.approx(expected, rel=1e-9)


def test_vuong_prefers_zip_when_there_are_structural_zeros():
    rng = np.random.default_rng(53)
    n = 900
    x = rng.normal(size=n)
    mu = np.exp(0.8 + 0.3 * x)
    zeros = rng.random(n) < 0.35
    ds = _dataset(pd.DataFrame({"x": x, "zinfl": np.where(zeros, 0, rng.poisson(mu)), "plain": rng.poisson(mu)}))
    assert _run(ds, "vuong", y="zinfl", x=["x"])["problem"] is True
    assert _run(ds, "vuong", y="plain", x=["x"])["problem"] is False
