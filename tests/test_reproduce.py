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
    f["spend"] = np.where(rng.random(len(f)) < 0.3, 0, rng.gamma(2, 3, len(f)))
    f["unit"] = rng.integers(0, 40, len(f)).astype(str)
    f["year"] = np.tile(np.arange(1390, 1400), len(f) // 10 + 1)[: len(f)]
    f = f.drop_duplicates(["unit", "year"]).reset_index(drop=True)
    return type_dataset(f, dataset_id="t", version=1, name="t", is_sample=True, overrides={})


CASES = {
    "ols": dict(y="income_million", robust=False), "ols-robust": dict(y="income_million", method="ols", robust=True),
    "olshac": dict(y="income_million"), "wls": dict(y="income_million"), "rlm": dict(y="income_million"),
    "quantile": dict(y="income_million"), "fe": dict(y="income_million", entity="unit", time="year"),
    "re": dict(y="income_million", entity="unit", time="year"), "iv": dict(y="income_million", endog=["education_years"], inst=["experience"]),
    "logit": dict(y="promoted"), "probit": dict(y="promoted"), "cloglog": dict(y="promoted"),
    "poisson": dict(y="counts"), "negbin": dict(y="counts"), "tobit": dict(y="spend"),
}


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
        tolerance = 1e-3 if case in ("negbin", "tobit") else 1e-5          # numerical optimisers stop at slightly different points
        assert table.loc[name, "coef"] == pytest.approx(row["b"], rel=tolerance, abs=1e-8), (case, name)
        assert table.loc[name, "se"] == pytest.approx(row["se"], rel=1e-3, abs=1e-8), (case, name)


def test_the_script_starts_with_the_stata_equivalent(ds):
    spec = ModelSpec(y="income_million", x=["age"], method="quantile", tau=0.25)
    keep: dict = {}
    model = fit_model(ds, spec, keep)
    with zipfile.ZipFile(io.BytesIO(build_bundle(keep, spec, model, "t"))) as z:
        text = z.read("reproduce.py").decode()
    assert "qreg" in text and "quantile(0.25)" in text


def test_methods_outside_the_export_return_nothing(ds):
    spec = ModelSpec(y="income_million", x=["age"], method="lasso")
    keep: dict = {}
    model = fit_model(ds, spec, keep)
    assert build_bundle(keep, spec, model, "t") is None
    assert "lasso" not in SUPPORTED
