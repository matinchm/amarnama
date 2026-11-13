"""The workflow bootstrap repeats the whole procedure and reports the selection distribution."""

import numpy as np
import pandas as pd
import pytest

from app.datasets.typing import type_dataset
from app.regression.spec import ModelSpec
from app.regression.workflow_boot import bootstrap_workflow, resample


def _typed(frame):
    return type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})


@pytest.fixture(scope="module")
def hetero():
    rng = np.random.default_rng(41)
    n = 200
    x = rng.normal(size=n)
    return _typed(pd.DataFrame({"x": x, "z": rng.normal(size=n), "y": 1 + 2 * x + rng.normal(size=n) * np.exp(0.7 * x)}))


def test_bootstrap_interval_contains_the_truth_and_reports_what_was_chosen(hetero):
    out = bootstrap_workflow(hetero, ModelSpec(y="y", x=["x", "z"]), B=60, seed=1, test_ids=["bp", "white"])
    assert out["failed"] <= 3 and out["ok"] >= 57
    assert out["original_method"] in ("ols+robust", "wls", "ols")
    x = out["coefficients"]["x"]
    assert x["percentile"][0] < 2.0 < x["percentile"][1]
    assert x["boot_se"] > 0
    assert abs(sum(s["share"] for s in out["selection"]) - 1.0) < 1e-9


def test_the_bootstrap_is_reproducible_from_the_seed(hetero):
    a = bootstrap_workflow(hetero, ModelSpec(y="y", x=["x"]), B=20, seed=7, test_ids=["bp"])
    b = bootstrap_workflow(hetero, ModelSpec(y="y", x=["x"]), B=20, seed=7, test_ids=["bp"])
    assert a["coefficients"]["x"]["percentile"] == b["coefficients"]["x"]["percentile"]


def test_resampling_follows_the_structure_of_the_data():
    rng = np.random.default_rng(3)
    panel = _typed(pd.DataFrame({"unit": np.repeat([f"u{i}" for i in range(10)], 6), "year": np.tile(np.arange(6), 10), "x": rng.normal(size=60), "y": rng.normal(size=60)}))
    sample, _ = resample(panel, ModelSpec(y="y", x=["x"], entity="unit", time="year"), rng)
    counts = sample.groupby("unit").size()
    assert len(sample) == 60 and (counts == 6).all()                    # whole entities are drawn, each draw is its own unit
    series = _typed(pd.DataFrame({"year": np.arange(100), "x": rng.normal(size=100), "y": rng.normal(size=100)}))
    block, _ = resample(series, ModelSpec(y="y", x=["x"], time="year"), rng)
    assert len(block) == 100 and list(block["year"]) == list(range(100))
    cross = _typed(pd.DataFrame({"x": rng.normal(size=50), "y": rng.normal(size=50)}))
    cases, _ = resample(cross, ModelSpec(y="y", x=["x"]), rng)
    assert len(cases) == 50 and cases["x"].nunique() < 50


def test_resampled_data_keeps_the_original_column_types():
    from app.regression.workflow_boot import overrides_of

    rng = np.random.default_rng(9)
    frame = pd.DataFrame({"x": rng.normal(size=40), "y": rng.integers(1000, 9000, size=40).astype(float)})     # whole numbers, many values
    ds = _typed(frame)
    assert ds.column("y").type == "numeric"
    sample = frame.iloc[[0, 1, 2, 3, 4, 5] * 6 + [6, 6, 6, 6]].reset_index(drop=True)                          # only 7 distinct values left
    retyped = type_dataset(sample, dataset_id="b", version=1, name="b", is_sample=False, overrides=overrides_of(ds))
    assert retyped.column("y").type == "numeric"
    assert type_dataset(sample, dataset_id="b", version=1, name="b", is_sample=False, overrides={}).column("y").type == "ordinal"
