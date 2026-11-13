"""The written decision procedure and the code must agree, and each rule must behave as documented."""

from pathlib import Path

import numpy as np
import pandas as pd

from app.datasets.typing import type_dataset
from app.regression import advisor
from app.regression.spec import ModelSpec


def _typed(frame):
    return type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})


import pytest


@pytest.fixture(scope="module")
def noisy_frame():
    rng = np.random.default_rng(70)
    n = 400
    x = rng.uniform(1, 10, n)
    return pd.DataFrame({"x": x, "y": 2 * x + rng.normal(size=n) * x})


def test_the_document_is_the_rendered_procedure():
    path = Path(__file__).resolve().parent.parent / "docs" / "advisor-procedure.md"
    assert path.read_text(encoding="utf-8") == advisor.render_procedure()


def test_binary_ordinal_and_categorical_outcomes(data):
    for y, expected in (("promoted", ["logit", "probit", "cloglog"]), ("job_satisfaction", ["ologit", "oprobit"]), ("city", ["mlogit"])):
        items = advisor._recommend(data, data.column(y), ModelSpec(y=y, x=["age"]))
        assert [i["id"] for i in items] == expected


def test_count_outcomes_follow_overdispersion():
    rng = np.random.default_rng(31)
    n = 800
    x = rng.normal(size=n)
    mu = np.exp(1 + 0.3 * x)
    ds = _typed(pd.DataFrame({"x": x, "poisson": rng.poisson(mu), "negbin": rng.negative_binomial(2, 2 / (2 + mu))}))
    assert advisor._recommend(ds, ds.column("negbin"), ModelSpec(y="negbin", x=["x"]))[0]["id"] == "negbin"
    assert advisor._recommend(ds, ds.column("poisson"), ModelSpec(y="poisson", x=["x"]))[0]["id"] == "poisson"


def test_collinearity_recommends_ridge_and_outliers_robust_regression():
    rng = np.random.default_rng(32)
    n = 300
    a = rng.normal(size=n)
    y = a + rng.normal(size=n)
    y[:25] += rng.normal(size=25) * 40                                  # heavy contamination
    ds = _typed(pd.DataFrame({"a": a, "b": a + rng.normal(size=n) * 0.03, "y": y}))
    ids = [i["id"] for i in advisor._recommend(ds, ds.column("y"), ModelSpec(y="y", x=["a", "b"]))]
    assert "ridge" in ids and ("rlm" in ids or "quantile" in ids)


def test_panel_and_autocorrelation_results_steer_the_advice(data, monkeypatch):
    spec = ModelSpec(y="income_million", x=["age"], entity="city", time="age")
    monkeypatch.setattr(advisor, "_results", lambda ds, s: {"bg": True, "hausman": False, "bp": False})
    ids = [i["id"] for i in advisor._recommend(data, data.column("income_million"), spec)]
    assert ids[0] == "re" and "olshac" in ids and "glsar" in ids
    monkeypatch.setattr(advisor, "_results", lambda ds, s: {"hausman": True})
    assert advisor._recommend(data, data.column("income_million"), spec)[0]["id"] == "fe"


def test_endogeneity_and_weak_instruments_choose_iv_or_liml(data, monkeypatch):
    spec = ModelSpec(y="income_million", x=["education_years", "age"], endog=["education_years"], inst=["experience"])
    monkeypatch.setattr(advisor, "_results", lambda ds, s: {"dwh": True, "weak": False})
    assert advisor._recommend(data, data.column("income_million"), spec)[0]["id"] == "iv"
    monkeypatch.setattr(advisor, "_results", lambda ds, s: {"dwh": True, "weak": True})
    assert advisor._recommend(data, data.column("income_million"), spec)[0]["id"] == "liml"


def test_time_tests_count_only_when_a_time_variable_is_chosen(monkeypatch):
    rng = np.random.default_rng(71)
    n = 200
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.8 * e[t - 1] + rng.normal()
    x = rng.normal(size=n)
    ds = _typed(pd.DataFrame({"year": np.arange(1300, 1300 + n), "x": x, "y": x + e}))
    flags_without = advisor.background_results(ds, ModelSpec(y="y", x=["x"]))
    flags_with = advisor.background_results(ds, ModelSpec(y="y", x=["x"], time="year"))
    assert not ({"dw", "bg", "ljung", "adf", "kpss"} & set(flags_without))
    assert flags_with["dw"] is True and flags_with["bg"] is True
    ids = [i["id"] for i in advisor._recommend(ds, ds.column("y"), ModelSpec(y="y", x=["x"], time="year"))]
    assert "olshac" in ids
    assert "olshac" not in [i["id"] for i in advisor._recommend(ds, ds.column("y"), ModelSpec(y="y", x=["x"]))]


def test_binary_outcome_with_a_poor_logit_fit_leads_with_cloglog(data, monkeypatch):
    monkeypatch.setattr(advisor, "_results", lambda ds, s: {"hosmer": True})
    items = advisor._recommend(data, data.column("promoted"), ModelSpec(y="promoted", x=["age"]))
    assert items[0]["id"] == "cloglog" and {i["id"] for i in items} == {"logit", "probit", "cloglog"}


def test_zero_inflation_tests_choose_the_zero_inflated_models(data, monkeypatch):
    rng = np.random.default_rng(72)
    n = 400
    ds = _typed(pd.DataFrame({"x": rng.normal(size=n), "c": rng.poisson(3, size=n)}))
    spec = ModelSpec(y="c", x=["x"])
    monkeypatch.setattr(advisor, "_results", lambda d, s: {"overdispersion": False, "vuong": True})
    assert advisor._recommend(ds, ds.column("c"), spec)[0]["id"] == "zip"
    monkeypatch.setattr(advisor, "_results", lambda d, s: {"overdispersion": True, "zeroinfl": True})
    ids = [i["id"] for i in advisor._recommend(ds, ds.column("c"), spec)]
    assert ids[:2] == ["negbin", "zinb"]            # overdispersion explains the zeros first; zero-inflation stays as an alternative


def test_background_tests_are_not_shown_on_the_tests_tab(noisy_frame, monkeypatch):
    from app.core import cache
    from app.hypothesis import runner

    store: dict = {}
    monkeypatch.setattr(cache, "get_json", lambda key: store.get(key))
    monkeypatch.setattr(cache, "set_json", lambda key, value, ttl=None: store.__setitem__(key, value))
    ds = _typed(noisy_frame)
    spec = ModelSpec(y="y", x=["x"])
    result = advisor.analysis(ds, ds.column("y"), spec)
    assert result["summary"]["count"] > 5 and "bp" in result["summary"]["flagged"]
    assert runner.stored_result(ds, spec, None, "bp") is None             # nothing the Tests tab would show
    again = advisor.analysis(ds, ds.column("y"), spec)                    # second call is served from the cache
    assert again == result
