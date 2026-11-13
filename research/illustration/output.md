# Worked example (n = 16)

Outcome `TOTEMP`, predictors `GNP`, `UNEMP`, `ARMED`, time `YEAR`.

## 1. Classical OLS (no diagnostics)

| Variable | Coefficient | Std. error | 95% interval |
|---|---:|---:|---|
| GNP | 0.0408 | 0.0022 | [0.0360, 0.0456] |
| UNEMP | -0.7968 | 0.2134 | [-1.2618, -0.3319] |
| ARMED | -0.4828 | 0.2552 | [-1.0387, 0.0732] |

## 2. Diagnostics and the advisor

Tests run: 21. Flagged at 5 %: dw, reset, adf, kpss, coint, granger.

Recommended: ols, olshac

Result of `ols`:

| Variable | Coefficient | Std. error | 95% interval |
|---|---:|---:|---|
| GNP | 0.0408 | 0.0022 | [0.0360, 0.0456] |
| UNEMP | -0.7968 | 0.2134 | [-1.2618, -0.3319] |
| ARMED | -0.4828 | 0.2552 | [-1.0387, 0.0732] |

## 3. Bootstrap of the whole workflow (B = 499)

| Variable | Estimate | Model SE | Bootstrap SE | 95% percentile interval |
|---|---:|---:|---:|---|
| GNP | 0.0408 | 0.0022 | 0.0048 | [0.0309, 0.0504] |
| UNEMP | -0.7968 | 0.2134 | 0.1603 | [-1.1935, -0.6032] |
| ARMED | -0.4828 | 0.2552 | 0.6565 | [-2.5739, 0.2903] |

Selection across resamples: ols 69%, ols+robust 31%
(0 of 499 resamples failed.)
