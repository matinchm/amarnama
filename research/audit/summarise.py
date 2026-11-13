"""Summarise the coded sample.   python research/audit/summarise.py research/audit/coding_sheet.csv [second_coder.csv]"""

import sys

import pandas as pd
from scipy import stats

YES_NO = ["diagnostics_reported", "choice_conditioned", "robust_default", "pretest_caveat", "multiple_testing"]


def share(series: pd.Series) -> str:
    valid = series[series.isin(["yes", "no"])]
    if not len(valid):
        return "—"
    k, n = int((valid == "yes").sum()), len(valid)
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f"{k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]"


def kappa(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    both = pd.DataFrame({"a": a, "b": b}).dropna()
    agree = (both["a"] == both["b"]).mean()
    expected = sum((both["a"] == v).mean() * (both["b"] == v).mean() for v in set(both["a"]) | set(both["b"]))
    return float(agree), float((agree - expected) / (1 - expected)) if expected < 1 else float("nan")


def main(path: str, second: str | None = None) -> None:
    sheet = pd.read_csv(path)
    print(f"# Practice audit: {len(sheet)} papers\n")
    for label, group in [("All", sheet), *list(sheet.groupby("group"))]:
        print(f"## {label} (n = {len(group)})\n")
        for column in YES_NO:
            print(f"* {column}: {share(group[column])}")
        print(f"* median n_obs: {group['n_obs'].median()}; share with n_obs < 50: {(group['n_obs'] < 50).mean():.0%}")
        conditioned = group[group["choice_conditioned"] == "yes"]
        if len(conditioned):
            print(f"* among choice_conditioned = yes, pretest caveat stated: {share(conditioned['pretest_caveat'])}")
        print()
    if second:
        other = pd.read_csv(second)
        merged = sheet.merge(other, on="paper_id", suffixes=("_1", "_2"))
        print(f"## Inter-coder agreement ({len(merged)} papers)\n")
        for column in YES_NO:
            agree, k = kappa(merged[f"{column}_1"], merged[f"{column}_2"])
            print(f"* {column}: agreement {agree:.0%}, kappa {k:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
