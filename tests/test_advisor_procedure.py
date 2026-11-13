"""The written decision procedure and the code must agree, and each rule must behave as documented."""

from pathlib import Path

import numpy as np
import pandas as pd

from app.datasets.typing import type_dataset
from app.regression import advisor
from app.regression.spec import ModelSpec


def _typed(frame):
    return type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})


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


def test_stored_autocorrelation_and_hausman_results_steer_the_advice(data, monkeypatch):
    spec = ModelSpec(y="income_million", x=["age"], entity="city")
    monkeypatch.setattr(advisor, "_stored", lambda ds, s, test_id: {"bg": True, "hausman": False}.get(test_id))
    ids = [i["id"] for i in advisor._recommend(data, data.column("income_million"), spec)]
    assert ids[0] == "re" and "olshac" in ids
