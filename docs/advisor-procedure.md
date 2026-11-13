# The advisor's decision procedure (version 1.1)

This document is the specification of `app/regression/advisor.py`. A test (`tests/test_advisor_procedure.py`) fails if the
text below and the code disagree, and the advisor version changes whenever a rule changes.

## Inputs

* the type of the outcome (binary, ordinal, categorical, numeric);
* the selected predictors (the checks below run only when there is at least one);
* results the user already produced on the Tests tab for the **same** outcome, predictors, entity and time variable
  (`bg`, `dw`, `hausman`, `dwh`); they are never recomputed here.

## Quick checks (numeric outcomes, computed on the selected variables)

| Check | Test | Flag when |
|---|---|---|
| heteroskedasticity | Breusch-Pagan (`bp`) **or** White (`white`) | p < 0.05 |
| non-normal residuals | Jarque-Bera (`jb`) | p < 0.05 |
| influential rows | Cook's distance (`cook`) | max D > 0.5, or more than 10 % of rows with D > 4/n |
| collinearity | VIF (`vif`) | max VIF > 10 |
| overdispersion (count-like outcome) | Cameron-Trivedi (`overdispersion`) | one-sided p < 0.05 |
| excess zeros (count-like outcome) | `zeroinfl` | one-sided p < 0.05 |

An outcome is **count-like** when every value is a non-negative integer, it takes at least three distinct values and its
median is at most 20.

## Rules, in order

1. **Binary outcome** → `logit`, `probit`, `cloglog`.
2. **Ordinal outcome** → `ologit`, `oprobit`.
3. **Categorical outcome** → `mlogit`.
4. **Count-like numeric outcome** → `negbin` if overdispersed, otherwise `poisson`; add `zip` if there are excess zeros;
   if not overdispersed, list `negbin` last as the alternative.
5. **Other numeric outcomes** (in this order, then de-duplicated, at most 4 kept):
   1. heteroskedasticity flagged → `ols` with robust standard errors, then `wls`; otherwise `ols`;
   2. non-normal residuals → `rlm`, and also `quantile` when there are influential rows too; influential rows alone → `rlm`;
   3. collinearity flagged → `ridge`;
   4. a stored Tests-tab result shows autocorrelation (`bg` or `dw` flagged) → `olshac`;
   5. an entity is chosen and a stored Hausman test exists → `fe` first when it rejects, `re` first when it does not;
   6. endogenous variables and instruments are chosen and a stored Durbin-Wu-Hausman test rejects → `iv` first.

## What the procedure does not do

It is a **pretest procedure**: the method is chosen with tests computed on the same data, so the reported standard errors
of the chosen method do not account for the selection step (Judge and Bock 1978; Leeb and Potscher 2005). Every
recommendation is shown with that disclosure, and the report lists the tests behind the choice. The raw (unadjusted)
p-values are used for decisions; the Tests tab also shows Holm-adjusted p-values for a run of many tests.
For intervals that include the selection step, bootstrap the whole workflow (`workflow_boot.py`).

OLS uses robust (HC1) standard errors by default from 50 observations, because that choice does not depend on a pretest.
