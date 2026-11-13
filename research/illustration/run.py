"""Worked example: one small annual series, three answers side by side.

  python -m research.illustration.run                       (public Longley data, n = 16)
  python -m research.illustration.run --data my.csv --y y --x x1,x2 --time year      (your own series)

1. the classical OLS result (what a user who ran no diagnostics reports);
2. what the advisor recommends after the Tests-tab diagnostics, and the result of that method;
3. the bootstrap of the whole workflow: intervals that include the selection step, and how often each method was chosen."""

import argparse
import warnings

import numpy as np
import pandas as pd

from app.core import cache
from app.datasets.typing import type_dataset
from app.hypothesis import runner
from app.hypothesis.catalog import TESTS
from app.regression import advisor
from app.regression.engine import fit_model
from app.regression.spec import ModelSpec
from app.regression.workflow_boot import bootstrap_workflow


def load_default() -> tuple[pd.DataFrame, str, list[str], str]:
    from statsmodels.datasets import longley

    raw = longley.load_pandas().data
    frame = raw[["TOTEMP", "GNP", "UNEMP", "ARMED", "YEAR"]].astype(float)
    return frame, "TOTEMP", ["GNP", "UNEMP", "ARMED"], "YEAR"


def table(model: dict, names: list[str]) -> str:
    lines = ["| Variable | Coefficient | Std. error | 95% interval |", "|---|---:|---:|---|"]
    for row in model["rows"]:
        if row["name"] in names:
            lines.append(f"| {row['name']} | {row['b']:.4f} | {row['se']:.4f} | [{row['lo']:.4f}, {row['hi']:.4f}] |")
    return "\n".join(lines)


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data")
    parser.add_argument("--y")
    parser.add_argument("--x")
    parser.add_argument("--time")
    parser.add_argument("--b", type=int, default=499)
    args = parser.parse_args()
    if args.data:
        frame, y, xs, time = pd.read_csv(args.data), args.y, args.x.split(","), args.time
    else:
        frame, y, xs, time = load_default()
    ds = type_dataset(frame, dataset_id="illustration", version=1, name="illustration", is_sample=False, overrides={"types": {time: "numeric"}})
    spec = ModelSpec(y=y, x=xs, time=time)
    out = [f"# Worked example (n = {len(frame)})\n", f"Outcome `{y}`, predictors {', '.join(f'`{x}`' for x in xs)}, time `{time}`.\n"]

    classical = fit_model(ds, spec.model_copy(update={"method": "ols", "robust": False}))
    out += ["## 1. Classical OLS (no diagnostics)\n", table(classical, xs), ""]

    with cache.in_memory():
        results = runner.run_all(ds, spec, None)
        flagged = [t.id for t in TESTS if results.get(t.id, {}).get("status") == "ok" and results[t.id]["problem"]]
        items = advisor._recommend(ds, ds.column(y), spec)
    out += ["## 2. Diagnostics and the advisor\n",
            f"Tests run: {len(results)}. Flagged at 5 %: {', '.join(flagged) if flagged else 'none'}.\n",
            "Recommended: " + ", ".join(i["id"] + ("+robust" if i["flags"].get("robust") else "") for i in items) + "\n"]
    chosen = next((i for i in items if i["id"] not in ("lasso", "ridge", "enet")), items[0])
    advised = fit_model(ds, spec.model_copy(update={"method": chosen["id"], "robust": True if chosen["flags"].get("robust") else None}))
    if "error" not in advised:
        out += [f"Result of `{chosen['id']}`:\n", table(advised, xs), ""]

    test_ids = [t.id for t in TESTS if t.id in ("bg", "dw", "hausman", "dwh") and not runner.setup_missing(t, spec, None)]
    boot = bootstrap_workflow(ds, spec, B=args.b, seed=0, test_ids=test_ids)
    out.append(f"## 3. Bootstrap of the whole workflow (B = {args.b})\n")
    if "error" in boot:
        out.append("The workflow could not be bootstrapped on these data.\n")
    else:
        out += ["| Variable | Estimate | Model SE | Bootstrap SE | 95% percentile interval |", "|---|---:|---:|---:|---|"]
        for name, c in boot["coefficients"].items():
            out.append(f"| {name} | {c['estimate']:.4f} | {c['model_se']:.4f} | {c['boot_se']:.4f} | [{c['percentile'][0]:.4f}, {c['percentile'][1]:.4f}] |")
        out += ["", "Selection across resamples: " + ", ".join(f"{s['method']} {s['share']:.0%}" for s in boot["selection"]), f"({boot['failed']} of {boot['B']} resamples failed.)"]
    print("\n".join(out))


if __name__ == "__main__":
    main()
