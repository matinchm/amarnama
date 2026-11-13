"""The reproducible bundle really reproduces the app's coefficients: run the generated script and compare."""

import io
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from app.datasets.typing import type_dataset
from app.exports.script import SUPPORTED, build_bundle
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


@pytest.fixture(scope="module")
def ds(frame):
    rng = np.random.default_rng(21)
    f = frame.copy()
    f["counts"] = rng.poisson(3, len(f))
    f["pos_income"] = np.exp(rng.normal(1, 0.5, len(f)))
    f["share"] = rng.beta(2, 5, len(f))
    f["w"] = rng.integers(1, 6, len(f)).astype(float) + rng.random(len(f))
    mu = np.exp(1.0 + 0.2 * rng.normal(size=len(f)))
    f["nbz"] = np.where(rng.random(len(f)) < 0.3, 0, rng.negative_binomial(2, 2 / (2 + mu)))
    f["spend"] = np.where(rng.random(len(f)) < 0.3, 0, rng.gamma(2, 3, len(f)))
    f["unit"] = rng.integers(0, 40, len(f)).astype(str)
    f["year"] = np.tile(np.arange(1390, 1400), len(f) // 10 + 1)[: len(f)]
    f = f.drop_duplicates(["unit", "year"]).reset_index(drop=True)
    return type_dataset(f, dataset_id="t", version=1, name="t", is_sample=True, overrides={"types": {"w": "numeric"}})


CASES = {
    "ols": dict(y="income_million", robust=False), "ols-robust": dict(y="income_million", method="ols", robust=True),
    "olshac": dict(y="income_million"), "wls": dict(y="income_million"), "rlm": dict(y="income_million"),
    "quantile": dict(y="income_million"), "fe": dict(y="income_million", entity="unit", time="year"),
    "re": dict(y="income_million", entity="unit", time="year"), "iv": dict(y="income_million", endog=["education_years"], inst=["experience"]),
    "logit": dict(y="promoted"), "probit": dict(y="promoted"), "cloglog": dict(y="promoted"),
    "poisson": dict(y="counts"), "negbin": dict(y="counts"), "tobit": dict(y="spend"),
    "be": dict(y="income_million", entity="unit", time="year"), "fd": dict(y="income_million", entity="unit", time="year"),
    "liml": dict(y="income_million", endog=["education_years"], inst=["experience"]), "gmm": dict(y="income_million", endog=["education_years"], inst=["experience"]),
    "gausslog": dict(y="pos_income"), "gamma": dict(y="pos_income"), "invgauss": dict(y="pos_income"), "fraclogit": dict(y="share"), "beta": dict(y="share"),
    "glsar": dict(y="income_million"), "genpoisson": dict(y="counts"), "zip": dict(y="counts"), "zinb": dict(y="nbz"),
    "ologit": dict(y="job_satisfaction"), "oprobit": dict(y="job_satisfaction"),
    "lasso": dict(y="income_million"), "ridge": dict(y="income_million"), "enet": dict(y="income_million"),
    "ols-weighted": dict(y="income_million", method="ols", weight="w"), "logit-weighted": dict(y="promoted", method="logit", weight="w"),
    "probit-weighted": dict(y="promoted", method="probit", weight="w"), "poisson-weighted": dict(y="counts", method="poisson", weight="w"),
}
LOOSE = {"negbin", "tobit", "genpoisson", "zip", "zinb", "ologit", "oprobit", "beta", "gamma", "invgauss", "gausslog", "glsar", "enet", "lasso", "ridge", "arima", "var", "ardl", "ecm"}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_generated_script_reproduces_the_coefficients(ds, tmp_path, case):
    options = dict(CASES[case])
    method = options.pop("method", case.split("-")[0])
    spec = ModelSpec(x=["age", "education_years", "weekly_hours"], method=method, **options)
    keep: dict = {}
    model = fit_model(ds, spec, keep)
    assert "error" not in model, model
    bundle = build_bundle(keep, spec, model, "test")
    assert bundle is not None
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        z.extractall(tmp_path)
    done = subprocess.run([sys.executable, "reproduce.py"], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-1500:]
    table = pd.read_csv(tmp_path / "coefficients_reproduced.csv", index_col=0)
    for row in model["rows"]:
        name = row["name"] if row["meta"] else "_cons"
        tolerance = 1e-3 if case in LOOSE else 1e-5          # numerical optimisers stop at slightly different points
        assert table.loc[name, "coef"] == pytest.approx(row["b"], rel=tolerance, abs=1e-4 if case in LOOSE else 1e-7), (case, name)
        assert table.loc[name, "se"] == pytest.approx(row["se"], rel=1e-3, abs=1e-8, nan_ok=True), (case, name)


def test_the_script_starts_with_the_stata_equivalent(ds):
    spec = ModelSpec(y="income_million", x=["age"], method="quantile", tau=0.25)
    keep: dict = {}
    model = fit_model(ds, spec, keep)
    with zipfile.ZipFile(io.BytesIO(build_bundle(keep, spec, model, "t"))) as z:
        text = z.read("reproduce.py").decode()
    assert "qreg" in text and "quantile(0.25)" in text


def test_methods_outside_the_export_return_nothing(ds):
    spec = ModelSpec(y="city", x=["age"], method="mlogit")
    keep: dict = {}
    model = fit_model(ds, spec, keep)
    assert build_bundle(keep, spec, model, "t") is None
    assert "mlogit" not in SUPPORTED


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(22)
    n = 220
    x = np.cumsum(rng.normal(size=n)) * 0.3 + rng.normal(size=n)
    z = rng.normal(size=n)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.5 * e[t - 1] + rng.normal()
    frame = pd.DataFrame({"year": np.arange(1300, 1300 + n), "x": x, "z": z, "y": 1 + 0.8 * x + 0.4 * z + e})
    return type_dataset(frame, dataset_id="ts", version=1, name="ts", is_sample=False, overrides={})


@pytest.mark.parametrize("method", ["arima", "var", "ardl", "ecm"])
def test_time_series_scripts_reproduce_the_app(series, tmp_path, method):
    spec = ModelSpec(y="y", x=["x", "z"], method=method, time="year")
    keep: dict = {}
    model = fit_model(series, spec, keep)
    assert "error" not in model, model
    bundle = build_bundle(keep, spec, model, "ts")
    assert bundle is not None
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        z.extractall(tmp_path)
    done = subprocess.run([sys.executable, "reproduce.py"], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-1500:]
    table = pd.read_csv(tmp_path / "coefficients_reproduced.csv", index_col=0)
    for row in model["rows"]:
        name = row["name"] if row["meta"] else "_cons"
        assert table.loc[name, "coef"] == pytest.approx(row["b"], rel=1e-3, abs=1e-6), (method, name)
