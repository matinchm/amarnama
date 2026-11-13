# The advisor's decision procedure (version 2.0)

This document is the specification of `app/regression/advisor.py`. A test (`tests/test_advisor_procedure.py`) fails if the
text below and the code disagree, and the advisor version changes whenever a rule changes.

## What runs

When variables are chosen, the advisor runs **every test of the Tests tab that applies** to them, in the background, on the same
data (about a second even on very large data, cached for an hour per set of variables). The results are not shown anywhere unless
the user runs the same test on the Tests tab; the recommendation card only says how many tests were behind the advice and which
ones flagged a problem. The D'Agostino test (normality of the outcome itself, not of the residuals) is left out. Tests that need a time order (`dw`, `bg`, `ljung`, `adf`, `kpss`, `coint`, `granger`) are used **only
when a time variable is chosen**: without it the stored row order is not a time order and their results would mean nothing.

## Rules, in order

1. **Binary outcome** → `logit`, `probit`, `cloglog`; when the Hosmer-Lemeshow test (`hosmer`) flags a poor logit fit, `cloglog` leads.
2. **Ordinal outcome** → `ologit`, `oprobit`.
3. **Categorical outcome** → `mlogit`.
4. **Count-like numeric outcome** (every value a non-negative integer, at least three distinct values, median at most 20):
   when `overdispersion` flags: `negbin` first, and `zinb` as an alternative if `zeroinfl` or `vuong` also flag (both compare with
   Poisson, so overdispersion alone can make them flag; the procedure cannot tell the two apart); otherwise: `zip` when `zeroinfl` or
   `vuong` flags excess zeros, then `poisson`, and `negbin` last as the alternative.
5. **Other numeric outcomes**, in this order, then de-duplicated, at most 5 kept:
   1. endogenous variables and instruments chosen and `dwh` flags endogeneity → `iv`, or `liml` when `weak` flags weak instruments;
   2. an entity is chosen: `fe` when `hausman` flags, `re` when it does not; and `ols` with robust errors when `poolability`
      finds no unit effects;
   3. any of `bp`, `white`, `gq`, `levene`, `bartlett` flags → `ols` with robust errors, then `wls`; otherwise `ols`;
   4. a time variable is chosen: any of `dw`, `bg`, `ljung` flags → `olshac`, then `glsar`; `adf` flags a unit root and `coint`
      finds no cointegration → `ecm`; `adf` flags a unit root otherwise → `ardl`;
   5. `jb` or `shapiro` flags → `rlm`, and also `quantile` when `cook` flags influential rows; `cook` alone → `rlm`;
   6. `vif` flags collinearity → `ridge`.
6. **Flagged problems that have no single method** (`reset`, `chow`, `cusum`) are counted in the summary shown to the user
   but do not change the list.

A test "flags" when its `problem` field is true (the decision rule written on each test card). Raw (unadjusted) p-values are used.

## What the procedure does not do

It is a **pretest procedure**: the method is chosen with tests computed on the same data, so the reported standard errors
of the chosen method do not account for the selection step (Judge and Bock 1978; Leeb and Potscher 2005). Every
recommendation is shown with that disclosure, and the report lists the tests behind the choice. Running more tests makes the
selection step larger, not smaller. For intervals that include the selection step, bootstrap the whole workflow
(`workflow_boot.py`).

OLS uses robust (HC1) standard errors by default from 50 observations, because that choice does not depend on a pretest.
