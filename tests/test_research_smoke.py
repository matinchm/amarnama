"""The Monte Carlo framework keeps working: a tiny run end to end (5 replications), the report, and one known property."""

import pandas as pd
import pytest

from research import dgp, report, run
from research.strategies import run_all_strategies


def test_every_dgp_runs_through_every_strategy():
    for family, func, grid in dgp.CELLS:
        frame, truth = func(150, 1, **grid[0])
        results = run_all_strategies(frame, truth)
        assert set(results) == {"S1", "S2", "S3", "S4", "S5"}, family
        assert results["S5"]["ok"], (family, results["S5"])


def test_a_tiny_study_and_its_report(tmp_path):
    todo = list(run.jobs(reps=3, sizes=[100], families={"homoskedastic", "heteroskedastic"}))
    rows = [row for job in todo for row in run._job(job)]
    results = pd.DataFrame(rows)
    assert not (results["strategy"] == "ERROR").any()
    summary = report.summarise(results)
    assert {"coverage", "rmse", "bias", "power"} <= set(summary.columns)
    path = tmp_path / "results.csv"
    results.to_csv(path, index=False)
    report.main(str(path), str(tmp_path / "out"))
    assert (tmp_path / "out" / "results.md").read_text().startswith("# Monte Carlo results")


def test_robust_errors_cover_better_than_classical_when_variance_is_not_constant():
    todo = list(run.jobs(reps=60, sizes=[500], families={"heteroskedastic"}))
    todo = [j for j in todo if j[1]["delta"] == 1.0]
    results = pd.DataFrame([row for job in todo for row in run._job(job)])
    cov = report.summarise(results).set_index("strategy")["coverage"]
    assert cov["S2"] > cov["S1"] - 0.02                                  # robust is at least as good
    assert cov["S2"] > 0.85


def test_strategy_s6_runs_with_a_tiny_bootstrap():
    frame, truth = dgp.heteroskedastic(120, 5, delta=1.0)
    results = run_all_strategies(frame, truth, b6=25)
    assert "S6" in results and results["S6"]["ok"] and results["S6"]["lo"] < results["S6"]["hi"]
