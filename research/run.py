"""Run the Monte Carlo study.

  python -m research.run --reps 1000 --out research/output/results.csv            (full study; hours on a laptop)
  python -m research.run --reps 5 --sizes 100 --families homoskedastic,heteroskedastic --out /tmp/smoke.csv   (smoke test)

One row per (family, parameters, n, replication, strategy). Seeds are fixed: replication r of cell c uses seed = base + hash-free
counter, so a run is exactly reproducible and cells can be re-run independently. Parallel over replications with multiprocessing."""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import warnings

import numpy as np
import pandas as pd

from research import dgp
from research.strategies import run_all_strategies

BASE_SEED = 20260101


def _job(args):
    family, params, n, rep, seed, b6 = args
    warnings.filterwarnings("ignore")
    func = next(f for fid, f, _ in dgp.CELLS if fid == family)
    frame, truth = func(n, seed, **params)
    out = []
    try:
        results = run_all_strategies(frame, truth, b6)
    except Exception as error:                                  # a failed replication is recorded, never dropped silently
        return [{"family": family, "params": json.dumps(params, sort_keys=True), "n": n, "rep": rep, "strategy": "ERROR", "method": repr(error)[:80],
                 "beta": np.nan, "se": np.nan, "lo": np.nan, "hi": np.nan, "ok": False, "truth": truth["beta"]}]
    for strategy, r in results.items():
        out.append({"family": family, "params": json.dumps(params, sort_keys=True), "n": n, "rep": rep, "strategy": strategy, "method": r["method"],
                    "beta": r["beta"], "se": r["se"], "lo": r["lo"], "hi": r["hi"], "ok": r["ok"], "truth": truth["beta"]})
    return out


def jobs(reps: int, sizes, families, b6: int = 0):
    counter = 0
    for family, _, grid in dgp.CELLS:
        if families and family not in families:
            continue
        for params, n in itertools.product(grid, sizes):
            for rep in range(reps):
                counter += 1
                yield (family, params, n, rep, BASE_SEED + counter, b6)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--sizes", default=",".join(map(str, dgp.SAMPLE_SIZES)))
    parser.add_argument("--families", default="")
    parser.add_argument("--out", default="research/output/results.csv")
    parser.add_argument("--b6", type=int, default=0, help="bootstrap replications for strategy S6 (0 = skip; slow: B x the cost of S4)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    families = {f for f in args.families.split(",") if f}
    todo = list(jobs(args.reps, sizes, families, args.b6))
    np.random.default_rng(BASE_SEED).shuffle(todo)            # shuffled so that a partial run covers every cell evenly
    rows = []
    partial = args.out + ".partial"
    with mp.Pool(args.workers) as pool:
        for i, chunk in enumerate(pool.imap_unordered(_job, todo, chunksize=4), 1):
            rows.extend(chunk)
            if i % 200 == 0:
                print(f"{i}/{len(todo)} replications", flush=True)
            if i % 3000 == 0:                                  # checkpoint: a long run can be reported on before it ends
                os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
                pd.DataFrame(rows).to_csv(partial, index=False)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
