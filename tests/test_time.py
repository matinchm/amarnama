"""An explicit time variable: Jalali dates, sorting, panel structure; results must not depend on stored row order."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.datasets.timeaxis import jalali_to_gregorian, time_values
from app.datasets.typing import type_dataset
from app.hypothesis import runner
from app.regression import panel
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec


def _typed(frame):
    return type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})


@pytest.mark.parametrize(("jalali", "gregorian"), [
    ((1402, 1, 1), (2023, 3, 21)), ((1403, 1, 1), (2024, 3, 20)), ((1399, 12, 30), (2021, 3, 20)),
    ((1400, 6, 31), (2021, 9, 22)), ((1404, 12, 29), (2026, 3, 20)),
])
def test_jalali_to_gregorian_known_dates(jalali, gregorian):
    assert jalali_to_gregorian(*jalali) == gregorian


def test_text_dates_in_both_calendars_sort_on_one_axis():
    frame = pd.DataFrame({"d": ["1402/01/01", "1401/12/29", "2023-03-22", "۱۴۰۲/۰۱/۰۳", "1402-02", None] * 4, "y": range(24)})
    ds = _typed(frame)
    assert ds.column("d").type == "date"
    values = time_values(ds, "d")
    assert values[0] == date(2023, 3, 21).toordinal()
    assert values[1] == date(2023, 3, 20).toordinal()            # 29 Esfand 1401
    assert values[2] == date(2023, 3, 22).toordinal()
    assert values[3] == date(2023, 3, 23).toordinal()
    assert values[4] == date(2023, 4, 21).toordinal()            # 1402-02 = first day of Ordibehesht
    assert np.isnan(values[5])


def test_structure_sorts_detects_duplicates_and_gaps():
    entities = np.array(["b", "a", "a", "b", "a"])
    time = np.array([2.0, 3.0, 1.0, 1.0, 2.0])
    s = panel.structure(entities, time)
    assert list(entities[s.order]) == ["a", "a", "a", "b", "b"] and list(time[s.order]) == [1, 2, 3, 1, 2]
    assert s.ok and not s.balanced
    dup = panel.structure(np.array(["a", "a"]), np.array([1.0, 1.0]))
    assert dup.duplicates == 1 and not dup.ok
    gap = panel.structure(np.array(["a", "a", "b", "b", "b"]), np.array([1.0, 3.0, 1.0, 2.0, 3.0]))
    assert gap.gaps


@pytest.fixture(scope="module")
def panel_frame():
    rng = np.random.default_rng(5)
    rows = []
    for unit in range(30):
        effect = rng.normal()
        for year in range(1390, 1400):
            x = rng.normal() + 0.5 * effect
            rows.append({"unit": f"u{unit}", "year": year, "x": x, "z": rng.normal(), "y": 1 + 2 * x + 0.5 * rng.normal() + effect})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("method", ["fe", "re", "be", "fd"])
def test_panel_results_do_not_depend_on_row_order(panel_frame, method):
    shuffled = panel_frame.sample(frac=1, random_state=1).reset_index(drop=True)
    spec = ModelSpec(y="y", x=["x", "z"], method=method, entity="unit", time="year")
    a, b = fit_model(_typed(panel_frame), spec), fit_model(_typed(shuffled), spec)
    assert "error" not in a and "error" not in b
    for ra, rb in zip(a["rows"], b["rows"], strict=True):
        assert ra["b"] == pytest.approx(rb["b"], rel=1e-8) and ra["se"] == pytest.approx(rb["se"], rel=1e-6)


def test_hausman_does_not_depend_on_row_order(panel_frame):
    spec = ModelSpec(y="y", x=["x", "z"], entity="unit", time="year")
    a = runner.run_test(runner.BY_ID["hausman"], runner.inputs_from(_typed(panel_frame), spec, None))
    shuffled = panel_frame.sample(frac=1, random_state=2).reset_index(drop=True)
    b = runner.run_test(runner.BY_ID["hausman"], runner.inputs_from(_typed(shuffled), spec, None))
    assert a["status"] == b["status"] == "ok" and a["stat"] == pytest.approx(b["stat"], rel=1e-6)


def test_unbalanced_panel_runs_and_says_so(panel_frame):
    thin = panel_frame.drop(panel_frame.sample(frac=0.15, random_state=3).index)
    model = fit_model(_typed(thin), ModelSpec(y="y", x=["x"], method="fe", entity="unit", time="year"))
    assert "error" not in model
    assert any(w["key"] == "warn.unbalancedPanel" for w in model["warnings"])


def test_duplicate_periods_are_rejected(panel_frame):
    doubled = pd.concat([panel_frame, panel_frame.head(3)], ignore_index=True)
    model = fit_model(_typed(doubled), ModelSpec(y="y", x=["x"], method="fe", entity="unit", time="year"))
    assert model["error"]["key"] == "err.duplicatePeriod"


def test_time_series_results_follow_the_time_variable_not_the_row_order():
    rng = np.random.default_rng(8)
    e = np.zeros(200)
    for i in range(1, 200):
        e[i] = 0.7 * e[i - 1] + rng.normal()
    x = rng.normal(size=200)
    frame = pd.DataFrame({"jdate": [f"{1380 + i // 12}/{i % 12 + 1:02d}/01" for i in range(200)], "x": x, "y": 0.5 * x + e})
    shuffled = frame.sample(frac=1, random_state=4).reset_index(drop=True)
    spec = ModelSpec(y="y", x=["x"], time="jdate")
    a = runner.run_test(runner.BY_ID["dw"], runner.inputs_from(_typed(frame), spec, None))
    b = runner.run_test(runner.BY_ID["dw"], runner.inputs_from(_typed(shuffled), spec, None))
    assert a["stat"] == pytest.approx(b["stat"], rel=1e-9) and a["stat"] < 1.0
    unsorted_stat = runner.run_test(runner.BY_ID["dw"], runner.inputs_from(_typed(shuffled), ModelSpec(y="y", x=["x"]), None))["stat"]
    assert unsorted_stat > 1.5                                   # shuffled rows hide the autocorrelation


def test_order_dependent_methods_warn_when_no_time_variable_is_given(panel_frame):
    model = fit_model(_typed(panel_frame), ModelSpec(y="y", x=["x"], method="olshac"))
    assert any(w["key"] == "warn.rowOrderAssumed" for w in model["warnings"])
    model = fit_model(_typed(panel_frame), ModelSpec(y="y", x=["x"], method="olshac", entity="unit", time="year"))
    assert not any(w["key"] == "warn.rowOrderAssumed" for w in model["warnings"])
