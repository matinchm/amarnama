"""Tables (Markdown and LaTeX) and figures from the Monte Carlo results.

  python -m research.report research/output/results.csv research/output
Metrics per (family, parameters, n, strategy): bias, RMSE, coverage of the 95 % interval, size and power of the t-test of the true
value / of zero, share of replications with no interval, and (for S3/S4) the selection frequencies. `pretest_cost` = coverage(S5) - coverage(S3)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    frame = results[results["strategy"] != "ERROR"].copy()
    frame["covered"] = (frame["lo"] <= frame["truth"]) & (frame["truth"] <= frame["hi"])
    frame["rejects_zero"] = (frame["lo"] > 0) | (frame["hi"] < 0)
    keys = ["family", "params", "n", "strategy"]

    def stats(g: pd.DataFrame) -> pd.Series:
        valid = g[g["ok"]]
        err = valid["beta"] - valid["truth"]
        return pd.Series({
            "reps": len(g), "no_interval": 1 - len(valid) / len(g) if len(g) else np.nan,
            "bias": err.mean(), "rmse": float(np.sqrt((err**2).mean())) if len(err) else np.nan,
            "coverage": valid["covered"].mean() if len(valid) else np.nan,
            "size": 1 - valid["covered"].mean() if len(valid) else np.nan,
            "power": valid["rejects_zero"].mean() if len(valid) else np.nan,
        })

    return frame.groupby(keys).apply(stats, include_groups=False).reset_index()


def selection_frequencies(results: pd.DataFrame) -> pd.DataFrame:
    chosen = results[results["strategy"].isin(["S3", "S4"])]
    table = chosen.groupby(["family", "params", "n", "strategy", "method"]).size().rename("count").reset_index()
    table["share"] = table["count"] / table.groupby(["family", "params", "n", "strategy"])["count"].transform("sum")
    return table


def pretest_cost(summary: pd.DataFrame) -> pd.DataFrame:
    wide = summary.pivot_table(index=["family", "params", "n"], columns="strategy", values="coverage").reset_index()
    for col in ("S2", "S3", "S4", "S5"):
        if col not in wide:
            wide[col] = np.nan
    wide["pretest_cost"] = wide["S5"] - wide["S3"]
    wide["pretest_cost_after_all_tests"] = wide["S5"] - wide["S4"]
    wide["advisor_minus_robust"] = wide["S3"] - wide["S2"]
    return wide


def to_markdown(frame: pd.DataFrame, digits: int = 3) -> str:
    shown = frame.copy()
    for col in shown.columns:
        if pd.api.types.is_float_dtype(shown[col]):
            shown[col] = shown[col].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    header = "| " + " | ".join(map(str, shown.columns)) + " |\n|" + "|".join("---" for _ in shown.columns) + "|\n"
    return header + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in shown.itertuples(index=False)) + "\n"


def figures(summary: pd.DataFrame, out: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    written = []
    for family, group in summary.groupby("family"):
        fig, ax = plt.subplots(figsize=(7, 4))
        for strategy, g in group.groupby("strategy"):
            agg = g.groupby("n")["coverage"].mean()
            ax.plot(agg.index, agg.values, marker="o", label=strategy)
        ax.axhline(0.95, color="grey", linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlabel("n")
        ax.set_ylabel("coverage of the 95% interval")
        ax.set_title(family)
        ax.legend()
        path = out / f"coverage_{family}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path.name)
    return written


def main(results_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(results_path)
    summary = summarise(results)
    summary.to_csv(out / "summary.csv", index=False)
    selection = selection_frequencies(results)
    cost = pretest_cost(summary)
    parts = ["# Monte Carlo results\n", f"Replications per cell: {int(summary['reps'].max())}. "
             f"Failed replications: {int((results['strategy'] == 'ERROR').sum())}.\n",
             "## Coverage, bias and RMSE by strategy\n", to_markdown(summary),
             "\n## Cost of pretesting (coverage of the oracle minus coverage of the advisor)\n", to_markdown(cost),
             "\n## What the advisor chose\n", to_markdown(selection)]
    (out / "results.md").write_text("\n".join(parts), encoding="utf-8")
    latex = summary.to_latex(index=False, float_format="%.3f", na_rep="")
    (out / "summary.tex").write_text(latex, encoding="utf-8")
    names = figures(summary, out)
    print(f"wrote results.md, summary.csv, summary.tex and {len(names)} figures to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
